// L7 - Flux optic dens Farneback.
// Viteza verticala a zonelor in miscare (+ = in jos) arata faza repetarii: "coboara" / "urca".
// Iesire: results/<clip>/flux_optic.csv, 6_flux_optic.png, 7_histograma_directii.png
#include "contor.h"

#include <fstream>

float FlowEstimator::update(const Mat& frame)
{
	Mat small, crnt;
	scale = (double)WIDTH / frame.cols;
	resize(frame, small, Size(), scale, scale, INTER_AREA);
	cvtColor(small, crnt, COLOR_BGR2GRAY);
	if (prev.empty() || prev.size() != crnt.size()) {
		prev = crnt;
		flow.release();
		return vy = 0;
	}
	// parametri: pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
	calcOpticalFlowFarneback(prev, crnt, flow, 0.5, 2, 9, 3, 5, 1.1, 0);
	prev = crnt;

	// viteza verticala mediana a pixelilor in miscare + histograma directiilor
	vector<float> vys;
	for (int i = 0; i < flow.rows; i++)
		for (int j = 0; j < flow.cols; j++) {
			Point2f f = flow.at<Point2f>(i, j);
			if (sqrt(f.x * f.x + f.y * f.y) <= MIN_VEL)
				continue;
			vys.push_back(f.y);
			float dir = atan2(f.y, f.x);		// axa y a imaginii este in jos
			if (dir < 0) dir += 2 * (float)CV_PI;
			hist[(int)round(dir / (2 * CV_PI / BINS)) % BINS]++;
		}
	vy = 0;
	if (vys.size() >= 20) {
		nth_element(vys.begin(), vys.begin() + vys.size() / 2, vys.end());
		vy = vys[vys.size() / 2];
	}
	return vy;
}

const char* directionName(float vy)
{
	return vy > FlowEstimator::MIN_VEL ? "coboara" : (vy < -FlowEstimator::MIN_VEL ? "urca" : "-");
}

// Codificare HSV: nuanta = directia, luminozitatea = viteza
static Mat flowToImage(const Mat& flow, float maxVel = 4.0f)
{
	Mat parts[2], mag, ang;
	split(flow, parts);
	cartToPolar(parts[0], parts[1], mag, ang, true);	// unghi in grade
	Mat hsv(flow.size(), CV_8UC3);
	for (int i = 0; i < flow.rows; i++)
		for (int j = 0; j < flow.cols; j++)
			hsv.at<Vec3b>(i, j) = Vec3b((uchar)(ang.at<float>(i, j) / 2), 255,
				saturate_cast<uchar>(mag.at<float>(i, j) * 255 / maxVel));
	Mat bgr;
	cvtColor(hsv, bgr, COLOR_HSV2BGR);
	return bgr;
}

// Histograma directiilor desenata cu OpenCV (ca showHistogramDir din L7)
static Mat drawHistogram(const vector<int>& hist)
{
	const int BINS = FlowEstimator::BINS;
	const char* names[BINS] = { "dr", "dr-jos", "jos", "st-jos", "st", "st-sus", "sus", "dr-sus" };
	int w = 640, h = 320, barW = w / BINS;
	Mat img(h, w, CV_8UC3, Scalar(255, 255, 255));
	int maxVal = *max_element(hist.begin(), hist.end());
	for (int k = 0; k < BINS; k++) {
		int barH = maxVal ? (int)((h - 60) * (double)hist[k] / maxVal) : 0;
		rectangle(img, Point(k * barW + 8, h - 30 - barH), Point((k + 1) * barW - 8, h - 30),
			Scalar(180, 120, 30), FILLED);
		putText(img, names[k], Point(k * barW + 10, h - 10), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 0, 0), 1);
	}
	putText(img, "Histograma directiilor fluxului optic", Point(10, 22), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 0, 0), 1);
	return img;
}

void L7_FluxOptic(const string& video, bool show)
{
	VideoCapture cap = openVideo(video);
	double fps = cap.get(CAP_PROP_FPS);
	if (fps <= 0) fps = 30;
	string folder = resultsFolder(video);

	ofstream csv(folder + "/flux_optic.csv");
	csv << "secunde,viteza_verticala,directie\n";

	FlowEstimator estimator;
	Mat frame, bestFlow;
	Size frameSize;	// dimensiunea cadrului afisat (ca in app.py), pentru figura salvata
	double bestVy = 0, totalMs = 0;
	int frameNum = -1, down = 0, up = 0;

	for (;;)
	{
		cap >> frame;
		if (frame.empty())
			break;
		++frameNum;
		frameSize = resizeFrame(frame).size();

		double t = (double)getTickCount();
		float vy = estimator.update(frame);
		totalMs += ((double)getTickCount() - t) / getTickFrequency() * 1000;
		if (estimator.flow.empty())
			continue;

		const char* dir = directionName(vy);
		down += vy > FlowEstimator::MIN_VEL;
		up += vy < -FlowEstimator::MIN_VEL;
		csv << format("%.3f,%.3f,%s\n", frameNum / fps, vy, dir);
		if (fabs(vy) > fabs(bestVy)) {
			bestVy = vy;
			bestFlow = estimator.flow.clone();
		}

		if (show)
		{
			Mat out = resizeFrame(frame);
			putText(out, format("Miscare: %s (vy = %.2f)", dir, vy), Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.8,
				Scalar(0, 255, 255), 2);
			imshow("sursa", out);
			imshow("flux optic", flowToImage(estimator.flow));
			if (waitKey(1) == 27)
				break;
		}
	}
	if (show)
		destroyAllWindows();
	if (bestFlow.empty()) {
		printf("Clipul e prea scurt pentru flux optic.\n");
		return;
	}

	Mat flowImg;
	resize(flowToImage(bestFlow), flowImg, frameSize);
	saveImage(folder + "/6_flux_optic.png", flowImg);
	saveImage(folder + "/7_histograma_directii.png", drawHistogram(estimator.hist));
	printf("Cadre: %d, timp mediu Farneback: %.2f ms/cadru\n", frameNum + 1, totalMs / (frameNum + 1));
	printf("Cadre in care persoana coboara: %d, urca: %d\n", down, up);
	printf("Rezultate salvate in %s\n", folder.c_str());
}
