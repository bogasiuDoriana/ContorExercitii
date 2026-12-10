// Vizualizare live: toate prelucrarile OpenCV desenate peste clip, in jurul persoanei.
//   L5  - conturul zonelor in miscare (cyan) si mesajul PAUZA
//   L7  - sagetile fluxului optic (galben) si directia miscarii
//   L10/L11 - chenarul persoanei gasit cu Haar + MBSAS (verde) si scorul lui
//   contorul (repetari, unghi) citit din results/<clip>/unghiuri.csv, salvat de app.py
// Iesire: results/<clip>/live.avi (clipul adnotat) si 10_live.png (un cadru, pentru documentatie)
#include "contor.h"

#include <filesystem>
#include <fstream>
#include <sstream>

struct CounterRow { string angle; string reps; };

// Coloanele "unghi_netezit" si "repetari" din unghiuri.csv, cate un rand pe cadru
static vector<CounterRow> readCounter(const string& path)
{
	vector<CounterRow> rows;
	ifstream f(path);
	string line, cell;
	if (!getline(f, line))
		return rows;
	int angleCol = -1, repsCol = -1, index = 0;
	stringstream header(line);
	while (getline(header, cell, ',')) {
		if (cell == "unghi_netezit") angleCol = index;
		if (cell == "repetari") repsCol = index;
		index++;
	}
	while (getline(f, line)) {
		CounterRow row;
		stringstream ss(line);
		for (int i = 0; getline(ss, cell, ','); i++) {
			if (i == angleCol) row.angle = cell;
			if (i == repsCol) row.reps = cell;
		}
		rows.push_back(row);
	}
	return rows;
}

static void drawLabel(Mat& img, const string& text, Point p, Scalar color, double scale = 0.7)
{
	putText(img, text, p, FONT_HERSHEY_SIMPLEX, scale, Scalar(0, 0, 0), 4, LINE_AA);
	putText(img, text, p, FONT_HERSHEY_SIMPLEX, scale, color, 2, LINE_AA);
}

void Live(const string& video, bool show)
{
	VideoCapture cap = openVideo(video);
	double fps = cap.get(CAP_PROP_FPS);
	if (fps <= 0) fps = 30;
	string folder = resultsFolder(video);
	vector<CounterRow> counter = readCounter(folder + "/unghiuri.csv");
	if (counter.empty())
		printf("Nu am gasit %s/unghiuri.csv: ruleaza intai python app.py %s (contorul nu va fi afisat)\n",
			folder.c_str(), video.c_str());

	HaarPersonDetector haar;
	bool haarOk = haar.load();
	MotionDetector motion;
	FlowEstimator flowEst;
	FlowRepCounter flowCounter;
	VideoWriter writer;
	const Scalar CYAN(255, 255, 0), YELLOW(0, 255, 255), GREEN(0, 220, 0), WHITE(255, 255, 255), RED(0, 0, 255);

	Person haarPerson{ Rect(), 0 };
	int frameNum = -1, total = (int)cap.get(CAP_PROP_FRAME_COUNT);
	Mat frame;
	for (;;)
	{
		cap >> frame;
		if (frame.empty())
			break;
		++frameNum;
		frame = resizeFrame(frame);
		Mat out = frame.clone();

		// L5: conturul zonelor in miscare
		Mat mask = motion.update(frame, frameNum / fps);
		vector<vector<Point>> contours;
		findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
		double minArea = 0.002 * frame.total();
		for (int i = 0; i < contours.size(); i++)
			if (contourArea(contours[i]) > minArea)
				drawContours(out, contours, i, CYAN, 2, LINE_AA);

		// L7: sagetile fluxului optic (pe o grila), marite de 4 ori ca sa se vada
		float vy = flowEst.update(frame);
		if (!flowEst.flow.empty())
			flowCounter.update(vy, flowEst.flow.rows);
		if (!flowEst.flow.empty()) {
			double inv = 1.0 / flowEst.scale;
			for (int i = 4; i < flowEst.flow.rows; i += 6)
				for (int j = 4; j < flowEst.flow.cols; j += 6) {
					Point2f f = flowEst.flow.at<Point2f>(i, j);
					if (sqrt(f.x * f.x + f.y * f.y) < 0.5f)
						continue;
					Point p0((int)(j * inv), (int)(i * inv));
					Point p1((int)((j + 4 * f.x) * inv), (int)((i + 4 * f.y) * inv));
					arrowedLine(out, p0, p1, YELLOW, 1, LINE_AA, 0, 0.3);
				}
		}

		// L10/L11: Haar + MBSAS la fiecare al 5-lea cadru (detectia e lenta); se pastreaza ultimul rezultat
		if (haarOk && frameNum % 5 == 0) {
			int mbh = frame.rows / 4;
			vector<Rect> fb, ub, lb;
			vector<Element> X;
			haar.detectParts(frame, mbh, fb, ub, lb);
			vector<Person> persons = GroupL11(fb, ub, lb, mbh, X);
			haarPerson = { Rect(), 0 };
			for (const Person& p : persons)
				if (p.cf > haarPerson.cf) haarPerson = p;
		}
		if (haarPerson.cf > 0) {
			rectangle(out, haarPerson.r, GREEN, 2, LINE_AA);
			drawLabel(out, format("Haar L11: %.2f", haarPerson.cf), haarPerson.r.tl() + Point(0, -8), GREEN, 0.6);
		}

		// panoul: contorul din Python + rezultatele OpenCV
		vector<pair<string, Scalar>> lines;
		if (frameNum < counter.size()) {
			lines.push_back({ "Repetari: " + (counter[frameNum].reps.empty() ? string("-") : counter[frameNum].reps), WHITE });
			if (!counter[frameNum].angle.empty())
				lines.push_back({ format("Unghi: %.0f deg", stod(counter[frameNum].angle)), WHITE });
		}
		lines.push_back({ format("Repetari flux optic (L7): %d", flowCounter.reps), YELLOW });
		lines.push_back({ string("Miscare (L7): ") + directionName(vy), YELLOW });
		lines.push_back({ motion.paused ? string("PAUZA (L5)") : format("Pixeli in miscare (L5): %.1f%%", 100 * motion.fraction),
			motion.paused ? RED : CYAN });
		lines.push_back({ haarPerson.cf > 0 ? format("Persoana Haar (L11): %.2f", haarPerson.cf)
			: string("Persoana Haar (L11): -"), GREEN });
		Mat overlay = out.clone();
		rectangle(overlay, Rect(0, 0, 380, 12 + 30 * (int)lines.size()), Scalar(0, 0, 0), FILLED);
		addWeighted(overlay, 0.5, out, 0.5, 0, out);
		for (int i = 0; i < lines.size(); i++)
			drawLabel(out, lines[i].first, Point(10, 30 + 30 * i), lines[i].second);

		if (!writer.isOpened())
			writer.open(folder + "/live.avi", VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, out.size());
		writer << out;
		if (frameNum == (total > 0 ? total / 2 : 0))
			saveImage(folder + "/10_live.png", out);
		if (show) {
			imshow("Contor exercitii - OpenCV live (ESC = iesire)", out);
			if (waitKey(1) == 27)
				break;
		}
	}
	if (show)
		destroyAllWindows();
	printf("Cadre: %d\nClip adnotat salvat in %s/live.avi\n", frameNum + 1, folder.c_str());
}
