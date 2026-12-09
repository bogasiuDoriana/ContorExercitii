// L11 - MBSAS (Modified Basic Sequential Algorithmic Scheme) aplicat pe unghiurile articulare.
// Citeste unghiuri.csv salvat de partea Python (app.py), imparte unghiurile in doua clustere
// ("sus" si "jos") si calculeaza pragurile masinii de stari pentru persoana din clip.
// Pragurile se dau apoi contorului:  python app.py <clip> --praguri JOS SUS
// Iesire: results/<clip>/praguri_mbsas.txt, 9_praguri_mbsas.png
#include "contor.h"

#include <filesystem>
#include <fstream>
#include <sstream>

vector<double> mbsas1D(const vector<double>& values, double theta, int q)
{
	if (values.empty())
		return {};
	vector<double> centers = { values[0] };
	vector<int> counts = { 1 };
	vector<bool> assigned(values.size(), false);
	assigned[0] = true;

	// Faza 1: un cluster nou pentru fiecare valoare mai departe de theta de toate clusterele (cel mult q)
	for (size_t i = 1; i < values.size(); i++) {
		double d = DBL_MAX;
		for (double c : centers) d = std::min(d, fabs(values[i] - c));
		if (d > theta && centers.size() < q) {
			centers.push_back(values[i]);
			counts.push_back(1);
			assigned[i] = true;
		}
	}
	// Faza 2: restul valorilor merg in clusterul cel mai apropiat; media se actualizeaza iterativ
	for (size_t i = 0; i < values.size(); i++) {
		if (assigned[i]) continue;
		int k = 0;
		for (int j = 1; j < centers.size(); j++)
			if (fabs(values[i] - centers[j]) < fabs(values[i] - centers[k])) k = j;
		centers[k] = (counts[k] * centers[k] + values[i]) / (counts[k] + 1);
		counts[k]++;
	}
	sort(centers.begin(), centers.end());
	return centers;
}

// Citeste coloana "unghi_netezit" (sau "unghi_grade") din unghiuri.csv; celulele goale se sar.
static vector<double> readAngles(const string& path)
{
	ifstream f(path);
	vector<double> values;
	string line, cell;
	if (!getline(f, line))
		return values;
	int column = -1, index = 0, fallback = -1;
	stringstream header(line);
	while (getline(header, cell, ',')) {
		if (cell == "unghi_netezit") column = index;
		if (cell == "unghi_grade") fallback = index;
		index++;
	}
	if (column < 0) column = fallback;
	if (column < 0)
		return values;
	while (getline(f, line)) {
		stringstream row(line);
		for (int i = 0; getline(row, cell, ','); i++)
			if (i == column && !cell.empty())
				values.push_back(stod(cell));
	}
	return values;
}

// Graficul unghiului, cu centroizii (gri) si pragurile (rosu = jos, verde = sus), desenat cu OpenCV
static Mat drawPlot(const vector<double>& values, double c0, double c1, double down, double up)
{
	int w = 900, h = 360, m = 40;
	Mat img(h, w, CV_8UC3, Scalar(255, 255, 255));
	auto Y = [&](double a) { return (int)(h - m - (h - 2 * m) * a / 180.0); };
	auto X = [&](size_t i) { return (int)(m + (w - 2 * m) * (double)i / std::max<size_t>(1, values.size() - 1)); };
	for (int a = 0; a <= 180; a += 45) {
		line(img, Point(m, Y(a)), Point(w - m, Y(a)), Scalar(230, 230, 230), 1);
		putText(img, to_string(a), Point(5, Y(a) + 4), FONT_HERSHEY_SIMPLEX, 0.4, Scalar(0, 0, 0), 1);
	}
	for (double c : { c0, c1 })
		line(img, Point(m, Y(c)), Point(w - m, Y(c)), Scalar(150, 150, 150), 1, LINE_AA);
	line(img, Point(m, Y(down)), Point(w - m, Y(down)), Scalar(0, 0, 255), 2, LINE_AA);
	line(img, Point(m, Y(up)), Point(w - m, Y(up)), Scalar(0, 160, 0), 2, LINE_AA);
	for (size_t i = 1; i < values.size(); i++)
		line(img, Point(X(i - 1), Y(values[i - 1])), Point(X(i), Y(values[i])), Scalar(180, 100, 30), 2, LINE_AA);
	putText(img, format("MBSAS: centroizi %.0f / %.0f grade, praguri jos %.0f, sus %.0f", c0, c1, down, up),
		Point(m, 22), FONT_HERSHEY_SIMPLEX, 0.55, Scalar(0, 0, 0), 1, LINE_AA);
	return img;
}

void L11_PraguriMBSAS(const string& csvPath, bool show)
{
	vector<double> values = readAngles(csvPath);
	if (values.empty()) {
		printf("Nu am gasit unghiuri in %s\n", csvPath.c_str());
		return;
	}
	const double theta = 30;		// pragul de disimilaritate, in grade
	const double minRange = 30;		// centroizii trebuie sa fie la cel putin 30 de grade unul de altul
	vector<double> c = mbsas1D(values, theta, 2);
	if (c.size() < 2 || c[1] - c[0] < minRange) {
		printf("Unghiurile nu formeaza doua grupuri distincte (persoana nu a facut repetari complete).\n");
		return;
	}
	double margin = 0.25 * (c[1] - c[0]);
	double down = c[0] + margin, up = c[1] - margin;

	// verificare: cate repetari ar numara masina de stari cu aceste praguri
	bool isDown = false;
	int reps = 0;
	for (double v : values) {
		if (!isDown && v < down) isDown = true;
		else if (isDown && v > up) { isDown = false; reps++; }
	}

	string folder = std::filesystem::path(csvPath).parent_path().string();
	if (folder.empty()) folder = ".";
	ofstream(folder + "/praguri_mbsas.txt") << format("%.1f %.1f\n", down, up);
	Mat plot = drawPlot(values, c[0], c[1], down, up);
	saveImage(folder + "/9_praguri_mbsas.png", plot);

	printf("Unghiuri citite: %d\n", (int)values.size());
	printf("Centroizi MBSAS: jos %.1f, sus %.1f grade\n", c[0], c[1]);
	printf("Praguri: jos %.1f, sus %.1f grade -> %d repetari\n", down, up, reps);
	printf("Pentru contor:  python app.py <clip> --praguri %.0f %.0f\n", down, up);
	printf("Rezultate salvate in %s\n", folder.c_str());
	if (show) {
		imshow("Praguri MBSAS", plot);
		waitKey(0);
		destroyAllWindows();
	}
}
