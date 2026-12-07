"""Etapa 2: netezirea unghiului si numararea repetarilor."""
from collections import deque

UP, DOWN = "sus", "jos"


class Smoother:
    """Medie mobila pe ultimele `window` unghiuri masurate.

    Un cadru fara unghi (None) nu intra in medie si intoarce None, dar nu sterge
    istoricul: dupa o acoperire scurta media continua din valorile anterioare.
    """

    def __init__(self, window=5):
        if window < 1:
            raise ValueError("window trebuie sa fie cel putin 1")
        self._values = deque(maxlen=window)

    def add(self, value):
        if value is None:
            return None
        self._values.append(value)
        return sum(self._values) / len(self._values)


class RepCounter:
    """Masina de stari "sus" -> "jos" -> "sus" cu histerezis.

    Starea devine "jos" doar sub pragul `down` si "sus" doar peste pragul `up`;
    intre praguri ramane cea de dinainte, asa ca oscilatiile mici nu schimba starea.
    O repetare se numara la revenirea in "sus" dupa o coborare din "sus" in "jos",
    deci o miscare incompleta (care nu coboara sub `down` sau nu urca peste `up`)
    nu se numara, si nici ridicarea daca persoana porneste din pozitia "jos".

    Exceptie la inceputul inregistrarii: daca primele unghiuri sunt intre praguri
    (clipul incepe in timpul unei coborari), coborarea se considera pornita din "sus",
    pentru ca persoana nu era jos.
    """

    def __init__(self, down=90, up=160):
        if down >= up:
            raise ValueError("pragul de jos trebuie sa fie mai mic decat cel de sus")
        self.down, self.up = down, up
        self.state = None  # necunoscuta pana la primul unghi in afara zonei dintre praguri
        self.count = 0
        self._started_up = False  # coborarea curenta a pornit din "sus"
        self._seen_above_down = False  # inainte de prima stare s-a vazut un unghi peste `down`

    def update(self, value):
        """Primeste unghiul (netezit) sau None si intoarce numarul de repetari."""
        if value is None:
            return self.count
        if value <= self.down:
            if self.state == UP or (self.state is None and self._seen_above_down):
                self._started_up = True
            self.state = DOWN
        elif self.state is None and value < self.up:
            self._seen_above_down = True
        elif value >= self.up:
            # o ridicare care nu a fost precedata de o coborare din "sus" e doar o jumatate de repetare
            if self.state == DOWN and self._started_up:
                self.count += 1
            self._started_up = False
            self.state = UP
        return self.count
