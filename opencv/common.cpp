// windows.h inaintea OpenCV: altfel ACCESS_MASK este ambiguu (using namespace cv)
#define NOMINMAX
#include <windows.h>
#include <filesystem>

#include "contor.h"

namespace fs = std::filesystem;

string resultsFolder(const string& source)
{
	fs::path folder = fs::path("results") / fs::path(source).stem();
	fs::create_directories(folder);
	return folder.string();
}

Mat resizeFrame(const Mat& frame, int maxSize)
{
	double scale = (double)maxSize / max(frame.rows, frame.cols);
	if (scale >= 1)
		return frame;
	Mat dst;
	resize(frame, dst, Size(), scale, scale, INTER_AREA);
	return dst;
}

VideoCapture openVideo(const string& path)
{
	VideoCapture cap(path);
	if (!cap.isOpened()) {
		printf("Nu pot deschide clipul: %s\n", path.c_str());
		exit(1);
	}
	return cap;
}

void saveImage(const string& path, const Mat& image)
{
	if (!imwrite(path, image))
		printf("Nu pot salva %s\n", path.c_str());
}

string exeFolder()
{
	char path[MAX_PATH];
	GetModuleFileNameA(NULL, path, MAX_PATH);
	return fs::path(path).parent_path().string();
}

Point rectCenter(const Rect& r)
{
	return Point(r.x + r.width / 2, r.y + r.height / 2);
}

void drawCross(Mat& img, Point p, int size, Scalar color, int thickness)
{
	line(img, Point(p.x - size / 2, p.y), Point(p.x + size / 2, p.y), color, thickness, 8);
	line(img, Point(p.x, p.y - size / 2), Point(p.x, p.y + size / 2), color, thickness, 8);
}
