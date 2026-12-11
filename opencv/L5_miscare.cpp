// L5 - Background subtraction cu medie glisanta (running average).
// Detecteaza zonele in miscare si intervalele in care persoana sta nemiscata (pauze).
// Iesire: results/<clip>/miscare.csv, 5_masca_miscare.png
#include "contor.h"

#include <fstream>

static const unsigned char TH = 15;			// diferenta minima de intensitate pentru "obiect"
static const double ALPHA = 0.05;			// viteza de actualizare a fundalului
static const double STILL_FRACTION = 0.01;	// sub 1% pixeli in miscare cadrul e "nemiscat"
static const double PAUSE_SECONDS = 2.0;	// pauza = nemiscat cel putin 2 secunde

Mat MotionDetector::update(const Mat& frame, double seconds)
{
	static const Mat element = getStructuringElement(MORPH_CROSS, Size(3, 3));
	Mat gray, dst;
	cvtColor(frame, gray, COLOR_BGR2GRAY);
	GaussianBlur(gray, gray, Size(5, 5), 0.8, 0.8);

	if (backgnd.empty() || backgnd.size() != gray.size()) {
		gray.convertTo(backgnd, CV_32F);	// primul cadru: modelul fundalului este chiar el
		dst = Mat::zeros(gray.size(), CV_8UC1);
	}
	else {
		Mat back8, diff;
		backgnd.convertTo(back8, CV_8U);
		absdiff(gray, back8, diff);
		threshold(diff, dst, TH, 255, THRESH_BINARY);	// obiect = diferenta > TH

		// eliminare zgomote: 2 eroziuni + 2 dilatari
		erode(dst, dst, element, Point(-1, -1), 2);
		dilate(dst, dst, element, Point(-1, -1), 2);

		// running average: fundal = alpha * cadru + (1 - alpha) * fundal
		accumulateWeighted(gray, backgnd, ALPHA);
	}

	// pauza: fractiunea de pixeli in miscare ramane mica cel putin PAUSE_SECONDS
	fraction = (double)countNonZero(dst) / dst.total();
	if (fraction >= STILL_FRACTION)
		stillSince = -1;
	else if (stillSince < 0)
		stillSince = seconds;
	paused = stillSince >= 0 && seconds - stillSince >= PAUSE_SECONDS;
	return dst;
}

void L5_Miscare(const string& video, bool show)
{
	VideoCapture cap = openVideo(video);
	double fps = cap.get(CAP_PROP_FPS);
	if (fps <= 0) fps = 30;
	bool camera = isCamera(video);
	int64 start = getTickCount();
	string folder = resultsFolder(video);

	MotionDetector motion;
	Mat frame, bestMask;
	double bestFraction = -1, totalMs = 0;
	int frameNum = -1, pauses = 0;
	bool wasPaused = false;

	ofstream csv(folder + "/miscare.csv");
	csv << "secunde,fractie_miscare,pauza\n";

	for (;;)
	{
		cap >> frame;
		if (frame.empty())
			break;
		++frameNum;
		frame = resizeFrame(frame);
		double seconds = elapsedSeconds(camera, frameNum, fps, start);

		double t = (double)getTickCount();
		Mat mask = motion.update(frame, seconds);
		totalMs += ((double)getTickCount() - t) / getTickFrequency() * 1000;

		if (motion.paused && !wasPaused)
			pauses++;
		wasPaused = motion.paused;
		csv << format("%.3f,%.4f,%d\n", seconds, motion.fraction, motion.paused ? 1 : 0);
		if (motion.fraction > bestFraction) {
			bestFraction = motion.fraction;
			bestMask = mask.clone();
		}

		if (show)
		{
			Mat out = frame.clone();
			putText(out, motion.paused ? "PAUZA" : format("miscare: %.1f%%", 100 * motion.fraction), Point(10, 30),
				FONT_HERSHEY_SIMPLEX, 0.8, motion.paused ? Scalar(0, 0, 255) : Scalar(0, 255, 0), 2);
			imshow("sursa", out);
			imshow("masca miscare", mask);
			if (waitKey(1) == 27)	// ESC
				break;
		}
	}
	if (show)
		destroyAllWindows();
	if (frameNum < 0) {
		printf("Nu am citit niciun cadru.\n");
		return;
	}

	saveImage(folder + "/5_masca_miscare.png", bestMask);
	printf("Cadre: %d, timp mediu: %.2f ms/cadru\n", frameNum + 1, totalMs / (frameNum + 1));
	printf("Miscare maxima: %.1f%% din pixeli; pauze detectate: %d\n", 100 * bestFraction, pauses);
	printf("Rezultate salvate in %s\n", folder.c_str());
}
