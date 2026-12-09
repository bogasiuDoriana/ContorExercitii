// L10 + L11 - Detectia persoanei cu cascade Haar (fullbody, upperbody, lowerbody).
// Partile corpului se grupeaza in persoane in doua feluri:
//   L10: reguli antropomorfice (centre pe aceeasi verticala, ordinea sus-jos, suprapuneri);
//   L11: clustering MBSAS pe centrele dreptunghiurilor, cu metrica L1 descompusa pe x si y.
// Termen de comparatie pentru MediaPipe (folosit in partea Python).
// Iesire: results/<clip>/haar_comparatie.csv, 8a_haar_l10.png, 8b_haar_l11_mbsas.png
#include "contor.h"

#include <fstream>

enum { FBODY = 1, UBODY = 2, LBODY = 4 };	// puteri ale lui 2, ca scorul sa se calculeze usor (L11)



static int RectArea(const Rect& r) { return r.width * r.height; }

// raportul arie(intersectie(a, b)) / arie(a)
static double Overlap(const Rect& a, const Rect& b)
{
	return RectArea(a) ? (double)RectArea(a & b) / RectArea(a) : 0.0;
}

// ------------------------------------------------------------ L10: validare antropomorfica
vector<Person> GroupL10(const vector<Rect>& fb, const vector<Rect>& ub, const vector<Rect>& lb, int mbh)
{
	vector<Person> persons;
	vector<int> fproc(fb.size(), 0), uproc(ub.size(), 0), lproc(lb.size(), 0);
	double maxDx = 0.5 * mbh;	// centre aproximativ pe aceeasi verticala

	// a. fullbody + upperbody + lowerbody -> 0.99
	for (int f = 0; f < fb.size(); f++)
		for (int u = 0; u < ub.size(); u++)
			for (int l = 0; l < lb.size(); l++)
			{
				if (fproc[f] || uproc[u] || lproc[l]) continue;
				Point cf = rectCenter(fb[f]), cu = rectCenter(ub[u]), cl = rectCenter(lb[l]);
				Rect ul = ub[u] | lb[l];
				double ratio = (double)RectArea(fb[f]) / RectArea(ul);
				if (abs(cf.x - cu.x) < maxDx && abs(cf.x - cl.x) < maxDx && abs(cu.x - cl.x) < maxDx &&
					cu.y < cf.y && cf.y < cl.y && ratio > 0.7 && ratio < 1.3)
				{
					persons.push_back({ fb[f] & ul, 0.99 });
					fproc[f] = uproc[u] = lproc[l] = 1;
				}
			}

	// b. upperbody + lowerbody -> 0.66
	for (int u = 0; u < ub.size(); u++)
		for (int l = 0; l < lb.size(); l++)
		{
			if (uproc[u] || lproc[l]) continue;
			Point cu = rectCenter(ub[u]), cl = rectCenter(lb[l]);
			if (abs(cu.x - cl.x) < maxDx && cu.y < cl.y && cl.y - cu.y < 2.5 * mbh) {
				persons.push_back({ ub[u] | lb[l], 0.66 });
				uproc[u] = lproc[l] = 1;
			}
		}

	// c. upperbody + fullbody -> 0.66
	for (int u = 0; u < ub.size(); u++)
		for (int f = 0; f < fb.size(); f++)
		{
			if (uproc[u] || fproc[f]) continue;
			Point cu = rectCenter(ub[u]), cf = rectCenter(fb[f]);
			if (abs(cu.x - cf.x) < maxDx && cu.y < cf.y && Overlap(ub[u], fb[f]) > 0.5) {
				persons.push_back({ ub[u] | fb[f], 0.66 });
				uproc[u] = fproc[f] = 1;
			}
		}

	// d. lowerbody + fullbody -> 0.66
	for (int l = 0; l < lb.size(); l++)
		for (int f = 0; f < fb.size(); f++)
		{
			if (lproc[l] || fproc[f]) continue;
			Point cl = rectCenter(lb[l]), cf = rectCenter(fb[f]);
			if (abs(cl.x - cf.x) < maxDx && cl.y > cf.y && Overlap(lb[l], fb[f]) > 0.5) {
				persons.push_back({ lb[l] | fb[f], 0.66 });
				lproc[l] = fproc[f] = 1;
			}
		}

	// e. partile ramase: ignorate daca se suprapun cu o persoana validata, altfel 0.33
	size_t nValid = persons.size();
	const vector<Rect>* bodies[3] = { &fb, &ub, &lb };
	vector<int>* proc[3] = { &fproc, &uproc, &lproc };
	for (int k = 0; k < 3; k++)
		for (int i = 0; i < bodies[k]->size(); i++)
		{
			if ((*proc[k])[i]) continue;
			Rect r = (*bodies[k])[i];
			bool overlap = false;
			for (size_t p = 0; p < nValid; p++)
				if (Overlap(r, persons[p].r) > 0.5) overlap = true;
			if (!overlap)
				persons.push_back({ r, 0.33 });
		}
	return persons;
}

// ------------------------------------------------------------ L11: clustering MBSAS

struct Cluster { double Xc, Yc; int Nc; };

vector<Person> GroupL11(const vector<Rect>& fb, const vector<Rect>& ub, const vector<Rect>& lb, int mbh,
	vector<Element>& X, int q)
{
	X.clear();
	for (const Rect& r : fb) X.push_back({ rectCenter(r), FBODY, -1, r });
	for (const Rect& r : ub) X.push_back({ rectCenter(r), UBODY, -1, r });
	for (const Rect& r : lb) X.push_back({ rectCenter(r), LBODY, -1, r });
	if (X.empty())
		return {};

	double thetaX = 0.5 * mbh, thetaY = 3.0 * mbh;
	vector<Cluster> Clusters;
	Clusters.push_back({ (double)X[0].center.x, (double)X[0].center.y, 1 });
	X[0].cluster = 0;

	// cel mai apropiat cluster dupa dx; intoarce si dx, dy fata de el
	auto nearest = [&](const Element& e, double& dx, double& dy) {
		int k = 0;
		dx = DBL_MAX;
		for (int j = 0; j < Clusters.size(); j++) {
			double d = fabs(e.center.x - Clusters[j].Xc);
			if (d < dx) { dx = d; k = j; }
		}
		dy = fabs(e.center.y - Clusters[k].Yc);
		return k;
	};

	// Faza 1: determinarea clusterelor
	for (int i = 1; i < X.size(); i++) {
		double dx, dy;
		nearest(X[i], dx, dy);
		if (dx > thetaX && Clusters.size() < q) {
			Clusters.push_back({ (double)X[i].center.x, (double)X[i].center.y, 1 });
			X[i].cluster = (int)Clusters.size() - 1;
		}
		else if (dy > thetaY && Clusters.size() < q) {	// aliniat pe orizontala, dar prea departe pe verticala
			Clusters.push_back({ (double)X[i].center.x, (double)X[i].center.y, 1 });
			X[i].cluster = (int)Clusters.size() - 1;
		}
	}

	// Faza 2: clasificarea sabloanelor + actualizarea vectorului mediu
	for (int i = 1; i < X.size(); i++) {
		if (X[i].cluster >= 0) continue;
		double dx, dy;
		int k = nearest(X[i], dx, dy);
		if (dx < thetaX && dy < thetaY) {
			Cluster& c = Clusters[k];
			c.Xc = (c.Nc * c.Xc + X[i].center.x) / (c.Nc + 1);
			c.Yc = (c.Nc * c.Yc + X[i].center.y) / (c.Nc + 1);
			c.Nc++;
			X[i].cluster = k;
		}
	}

	// o persoana pe cluster; scorul depinde de cate parti diferite ale corpului contine
	vector<Rect> boxes(Clusters.size());
	vector<int> classes(Clusters.size(), 0);
	for (const Element& e : X) {
		if (e.cluster < 0) continue;
		boxes[e.cluster] = classes[e.cluster] ? (boxes[e.cluster] | e.r) : e.r;
		classes[e.cluster] |= e.clasa;
	}
	vector<Person> persons;
	for (int k = 0; k < Clusters.size(); k++) {
		if (!classes[k]) continue;
		int parts = ((classes[k] & FBODY) != 0) + ((classes[k] & UBODY) != 0) + ((classes[k] & LBODY) != 0);
		persons.push_back({ boxes[k], parts == 3 ? 0.99 : (parts == 2 ? 0.66 : 0.33) });
	}
	return persons;
}

// ------------------------------------------------------------ afisare + rulare pe clip
static Mat Draw(const Mat& frame, const vector<Rect>& fb, const vector<Rect>& ub, const vector<Rect>& lb,
	const vector<Person>& persons, const vector<Element>* X = nullptr)
{
	Mat img = frame.clone();
	for (const Rect& r : fb) rectangle(img, r, Scalar(255, 255, 0), 1);		// cyan - fullbody
	for (const Rect& r : ub) rectangle(img, r, Scalar(255, 0, 255), 1);		// magenta - upperbody
	for (const Rect& r : lb) rectangle(img, r, Scalar(0, 255, 255), 1);		// galben - lowerbody
	if (X)
		for (const Element& e : *X) {
			drawCross(img, e.center, 10, Scalar(0, 0, 255), 2);
			if (e.cluster >= 0)
				putText(img, to_string(e.cluster), e.center + Point(8, 0), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 1);
		}
	for (const Person& p : persons) {
		rectangle(img, p.r, Scalar(0, 255, 0), 2);
		putText(img, format("%.2f", p.cf), p.r.tl() + Point(0, -4), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
	}
	return img;
}

// ------------------------------------------------------------ detectia partilor corpului
bool HaarPersonDetector::load()
{
	string dir = exeFolder() + "/";
	if (fullbody.load(dir + "haarcascade_fullbody.xml") && upperbody.load(dir + "haarcascade_upperbody.xml") &&
		lowerbody.load(dir + "haarcascade_lowerbody.xml"))
		return true;
	printf("Nu pot incarca cascadele Haar din %s\n", dir.c_str());
	return false;
}

void HaarPersonDetector::detectParts(const Mat& frame, int mbh, vector<Rect>& fb, vector<Rect>& ub, vector<Rect>& lb)
{
	Mat gray;
	cvtColor(frame, gray, COLOR_BGR2GRAY);
	equalizeHist(gray, gray);
	fullbody.detectMultiScale(gray, fb, 1.1, 2, 0, Size(mbh / 2, mbh));
	upperbody.detectMultiScale(gray, ub, 1.1, 2, 0, Size(mbh / 2, mbh / 2));
	lowerbody.detectMultiScale(gray, lb, 1.1, 2, 0, Size(mbh / 2, mbh / 2));
}

void L10_L11_Haar(const string& video, bool show, int step)
{
	HaarPersonDetector haar;
	if (!haar.load())
		return;
	VideoCapture cap = openVideo(video);
	string folder = resultsFolder(video);

	Mat frame, bestL10, bestL11;
	int frameNum = -1, tested = 0, foundL10 = 0, foundL11 = 0, bestParts = -1;
	double msHaar = 0, msL10 = 0, msL11 = 0;

	for (;;)
	{
		cap >> frame;
		if (frame.empty())
			break;
		if (++frameNum % step)
			continue;
		frame = resizeFrame(frame);
		tested++;
		int mbh = frame.rows / 4;	// minBodyHeight, relativ la inaltimea cadrului

		double t = (double)getTickCount();
		vector<Rect> fb, ub, lb;
		haar.detectParts(frame, mbh, fb, ub, lb);
		msHaar += ((double)getTickCount() - t) / getTickFrequency() * 1000;

		t = (double)getTickCount();
		vector<Person> pL10 = GroupL10(fb, ub, lb, mbh);
		msL10 += ((double)getTickCount() - t) / getTickFrequency() * 1000;

		t = (double)getTickCount();
		vector<Element> X;
		vector<Person> pL11 = GroupL11(fb, ub, lb, mbh, X);
		msL11 += ((double)getTickCount() - t) / getTickFrequency() * 1000;

		foundL10 += !pL10.empty();
		foundL11 += !pL11.empty();
		int parts = (int)(fb.size() + ub.size() + lb.size());
		Mat imgL11 = Draw(frame, fb, ub, lb, pL11, &X);
		if (parts > bestParts) {
			bestParts = parts;
			bestL10 = Draw(frame, fb, ub, lb, pL10);
			bestL11 = imgL11;
		}
		if (show) {
			imshow("Haar + L11 (MBSAS)", imgL11);
			if (waitKey(1) == 27)
				break;
		}
	}
	if (show)
		destroyAllWindows();
	if (tested == 0) {
		printf("Nu am citit niciun cadru.\n");
		return;
	}

	ofstream csv(folder + "/haar_comparatie.csv");
	csv << "metoda,cadre_testate,cadre_cu_persoana,rata_detectie_%,ms_pe_cadru\n";
	csv << format("Haar + L10,%d,%d,%.1f,%.1f\n", tested, foundL10, 100.0 * foundL10 / tested, (msHaar + msL10) / tested);
	csv << format("Haar + L11 (MBSAS),%d,%d,%.1f,%.1f\n", tested, foundL11, 100.0 * foundL11 / tested, (msHaar + msL11) / tested);
	printf("Cadre testate: %d (fiecare al %d-lea)\n", tested, step);
	printf("Haar + L10:          detectie %5.1f%%, %.1f ms/cadru\n", 100.0 * foundL10 / tested, (msHaar + msL10) / tested);
	printf("Haar + L11 (MBSAS):  detectie %5.1f%%, %.1f ms/cadru\n", 100.0 * foundL11 / tested, (msHaar + msL11) / tested);
	saveImage(folder + "/8a_haar_l10.png", bestL10);
	saveImage(folder + "/8b_haar_l11_mbsas.png", bestL11);
	printf("Rezultate salvate in %s\n", folder.c_str());
}
