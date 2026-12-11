// ContorOpenCV - partea OpenCV (C++) a contorului de exercitii fizice.
//
// Se ruleaza din folderul proiectului (contor-exercitii), ca rezultatele sa ajunga in results/:
//   opencv\x64\Release\ContorOpenCV.exe                                     meniu
//   opencv\x64\Release\ContorOpenCV.exe miscare videos\clip.mp4             L5
//   opencv\x64\Release\ContorOpenCV.exe flux    videos\clip.mp4             L7
//   opencv\x64\Release\ContorOpenCV.exe haar    videos\clip.mp4             L10 + L11
//   opencv\x64\Release\ContorOpenCV.exe praguri results\clip\unghiuri.csv   L11 (MBSAS)
//   opencv\x64\Release\ContorOpenCV.exe live    videos\clip.mp4             toate peste clip + contorul
//   opencv\x64\Release\ContorOpenCV.exe contor  videos\clip.mp4             L7: repetari doar din fluxul optic
// In loc de clip se poate da 0 = camera web (toate comenzile, in afara de praguri); iesire cu ESC.
// Optiunea --fara-afisare (la final) proceseaza fara ferestre.
#include "contor.h"

#include <iostream>
#include <opencv2/core/utils/logger.hpp>

static void usage()
{
	printf("Utilizare: ContorOpenCV.exe <miscare|flux|haar|praguri|live|contor> <fisier|0> [--fara-afisare]\n");
	printf("  0 = camera web (iesire cu ESC)\n");
}

static bool runCommand(const string& cmd, const string& file, bool show)
{
	if (cmd == "miscare") L5_Miscare(file, show);
	else if (cmd == "flux") L7_FluxOptic(file, show);
	else if (cmd == "haar") L10_L11_Haar(file, show);
	else if (cmd == "praguri") L11_PraguriMBSAS(file, show);
	else if (cmd == "live") Live(file, show);
	else if (cmd == "contor") L7_ContorFlux(file, show);
	else return false;
	return true;
}

int main(int argc, char** argv)
{
	utils::logging::setLogLevel(utils::logging::LOG_LEVEL_ERROR);

	if (argc >= 3) {
		// camera nu are sfarsit: fara fereastra nu s-ar putea opri cu ESC
		bool show = isCamera(argv[2]) || !(argc >= 4 && string(argv[3]) == "--fara-afisare");
		if (!runCommand(argv[1], argv[2], show)) {
			usage();
			return 1;
		}
		return 0;
	}
	if (argc == 2) {
		usage();
		return 1;
	}

	const char* commands[] = { "", "miscare", "flux", "haar", "praguri", "live", "contor" };
	for (;;)
	{
		printf("\nContor exercitii - partea OpenCV\n");
		printf(" 1 - L5: Detectia miscarii si a pauzelor (background subtraction)\n");
		printf(" 2 - L7: Flux optic Farneback (directia miscarii)\n");
		printf(" 3 - L10 + L11: Detectia persoanei cu Haar (validare L10 / clustering MBSAS)\n");
		printf(" 4 - L11: Praguri contor din unghiuri.csv (MBSAS)\n");
		printf(" 5 - Live: toate prelucrarile peste clip + contorul (dupa python app.py)\n");
		printf(" 6 - L7: Contor de repetari doar din fluxul optic (fara Python)\n");
		printf(" 0 - Iesire\n\nOptiune: ");
		int op = -1;
		if (!(cin >> op) || op == 0)
			break;
		if (op < 1 || op > 6)
			continue;
		printf(op == 4 ? "Calea catre unghiuri.csv: " : "Calea clipului (0 = camera web): ");
		string file;
		cin >> ws;
		getline(cin, file);
		runCommand(commands[op], file, true);
	}
	return 0;
}
