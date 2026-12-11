// Partea OpenCV (C++) a contorului de exercitii.
// Fiecare modul corespunde unui laborator:
//   L5_miscare.cpp         - background subtraction (medie glisanta), detectia pauzelor
//   L7_flux_optic.cpp      - flux optic dens Farneback, directia miscarii, histograma directiilor
//   L10_L11_haar.cpp       - detectia persoanei cu cascade Haar + validare L10 / clustering MBSAS L11
//   L11_mbsas_praguri.cpp  - pragurile contorului din unghiurile salvate de Python, prin MBSAS
//   live.cpp               - toate cele de mai sus desenate peste clip, impreuna cu contorul
#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// ---- common.cpp ----
// Folderul de rezultate pentru o sursa: results/<nume_fara_extensie>, relativ la folderul curent.
bool isCamera(const string& source);	// "0", "1"...: indexul camerei web
// Secundele scurse: la clip dupa numarul cadrului, la camera dupa ceas (camera da adesea mai putine cadre decat anunta)
double elapsedSeconds(bool camera, int frameNum, double fps, int64 start);
string resultsFolder(const string& source);
// Redimensioneaza cadrul astfel incat latura maxima sa fie cel mult maxSize (ca in app.py).
// INTER_AREA: calitate maxima; INTER_LINEAR: de cateva ori mai rapid (folosit in live)
Mat resizeFrame(const Mat& frame, int maxSize = 960, int interpolation = INTER_AREA);
// Deschide clipul; opreste programul cu mesaj daca nu se poate.
VideoCapture openVideo(const string& path);
// Scrie imaginea si afiseaza un mesaj de eroare daca nu reuseste.
void saveImage(const string& path, const Mat& image);
// Folderul in care se afla executabilul (acolo sunt copiate fisierele .xml).
string exeFolder();
Point rectCenter(const Rect& r);
void drawCross(Mat& img, Point p, int size, Scalar color, int thickness);

// ---- L5: detectia miscarii ----
class MotionDetector {
public:
	// Intoarce masca binara a miscarii (255 = obiect in miscare) si actualizeaza fraction / paused.
	Mat update(const Mat& frame, double seconds);
	double fraction = 0;	// fractiunea de pixeli in miscare din ultimul cadru
	bool paused = false;	// nemiscat de cel putin PAUSE_SECONDS
private:
	Mat backgnd;
	double stillSince = -1;
};

// ---- L7: flux optic ----
class FlowEstimator {
public:
	static const int WIDTH = 160;		// fluxul se calculeaza pe o imagine micsorata, pentru viteza
	static constexpr float MIN_VEL = 0.2f;	// pixeli/cadru; sub aceasta viteza pixelul e static
	static const int BINS = 8;			// directii: 0 = dreapta, 2 = jos, 4 = stanga, 6 = sus

	// Intoarce viteza verticala mediana a pixelilor in miscare (+ = in jos), in pixeli/cadru micsorat.
	float update(const Mat& frame);
	Mat flow;							// ultimul flux, in imaginea micsorata (gol la primul cadru)
	double scale = 1;					// imagine micsorata / cadru
	float vy = 0;
	vector<int> hist = vector<int>(BINS, 0);	// histograma directiilor, cumulata
	// Inaltimea zonei in miscare (percentilele 5-95 ale randurilor pixelilor in miscare), in pixeli
	// micsorati; tine minte maximul recent (scade cu 2% pe cadru), ca sa nu se strice in pauze.
	double movingHeight = 0;
private:
	Mat prev;
};
const char* directionName(float vy);

// Contor de repetari doar din fluxul optic (fara schelet / Python).
// Viteza verticala vy se aduna in timp: obtinem cat a coborat / urcat zona in miscare.
// Fiecare deplasare de cel putin AMPLITUDE * inaltimea zonei in miscare, intr-un sens, urmata de una
// in sens opus, e o "jumatate" de repetare (coborare sau urcare); doua jumatati = o repetare.
// Pragul se raporteaza la persoana, nu la imagine: o persoana filmata de departe se misca putini
// pixeli, dar tot ~15% din propria inaltime.
// Nu depinde de exercitiu: genuflexiuni / flotari (jos-sus) sau flexii (sus-jos) se numara la fel.
class FlowRepCounter {
public:
	static constexpr double AMPLITUDE = 0.15;	// fractiune din inaltimea zonei in miscare
	static constexpr double MIN_AMPLITUDE = 2;	// pixeli; pragul minim, ca zgomotul sa nu numere
	// vy in pixeli/cadru ai imaginii micsorate, movingHeight = FlowEstimator::movingHeight
	int update(float vy, double movingHeight);
	double amplitude = MIN_AMPLITUDE;	// pragul folosit la ultimul cadru, in pixeli
	int reps = 0;			// repetari complete
	int halves = 0;			// deplasari mari terminate (coborari + urcari)
	int dir = 0;			// sensul deplasarii curente: +1 in jos, -1 in sus, 0 inca necunoscut
	double pos = 0;			// deplasarea verticala cumulata, in pixeli (+ = in jos)
private:
	double extreme = 0;		// cel mai jos / cel mai sus punct al deplasarii curente
};

// ---- L10 + L11: detectia persoanei cu Haar ----
struct Person { Rect r; double cf; };
struct Element { Point center; int clasa; int cluster; Rect r; };	// cluster = -1: neatribuit

class HaarPersonDetector {
public:
	bool load();
	// Detecteaza partile corpului (fullbody, upperbody, lowerbody); mbh = inaltimea minima a corpului.
	void detectParts(const Mat& frame, int mbh, vector<Rect>& fb, vector<Rect>& ub, vector<Rect>& lb);
private:
	CascadeClassifier fullbody, upperbody, lowerbody;
};
vector<Person> GroupL10(const vector<Rect>& fb, const vector<Rect>& ub, const vector<Rect>& lb, int mbh);
vector<Person> GroupL11(const vector<Rect>& fb, const vector<Rect>& ub, const vector<Rect>& lb, int mbh,
	vector<Element>& X, int q = 5);

// ---- module (comenzi) ----
void L5_Miscare(const string& video, bool show);
void L7_FluxOptic(const string& video, bool show);
void L7_ContorFlux(const string& video, bool show);
void L10_L11_Haar(const string& video, bool show, int step = 5);
void L11_PraguriMBSAS(const string& csvPath, bool show);
void Live(const string& video, bool show);

// MBSAS 1D (L11), folosit pentru pragurile contorului. Intoarce centroizii, crescator.
vector<double> mbsas1D(const vector<double>& values, double theta, int q);
