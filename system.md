# 4. Implementacja systemu

Celem niniejszego rozdziału jest przedstawienie raportu z prac prowadzonych przy budowie systemu wieloagentowego sterowania robotami mobilnymi w środowisku magazynowym. Opis obejmuje plan prac, przebieg implementacji poszczególnych komponentów, napotkane trudności oraz korekty wprowadzone względem projektu przedstawionego w rozdziałach 2 i 3. Szczególny nacisk położono na elementy opracowane samodzielnie: strukturę kodu, formaty danych składowanych w plikach, protokół komunikacji z zewnętrznym systemem zleceń, sposób zakodowania algorytmów sterowania i uczenia oraz interfejs operatora.

Rozdział opisuje stan prac na dzień 25 grudnia 2026 r. Część funkcjonalności przewidzianych w projekcie działa w pełnym zakresie, a część znajduje się w trakcie integracji. Miejsca, w których w dokumencie pracy należy umieścić zrzuty ekranu, oznaczono w tekście jako `[ZRZUT EKRANU: ...]`. Same zrzuty nie zostały tu dołączone.

## Spis treści

- [4.1 Plan prac](#41-plan-prac)
- [4.2 Przebieg prac](#42-przebieg-prac)
- [4.3 Środowisko magazynowe](#43-środowisko-magazynowe)
  - [4.3.1 Format pliku mapy](#431-format-pliku-mapy)
  - [4.3.2 Obserwacja robota w magazynie](#432-obserwacja-robota-w-magazynie)
- [4.4 Roboty mobilne i sterowanie ruchem](#44-roboty-mobilne-i-sterowanie-ruchem)
  - [4.4.1 Przebieg zadania](#441-przebieg-zadania)
  - [4.4.2 Wybór ruchu i unikanie kolizji](#442-wybór-ruchu-i-unikanie-kolizji)
  - [4.4.3 Sterowanie ręczne](#443-sterowanie-ręczne)
- [4.5 Obsługa zleceń](#45-obsługa-zleceń)
- [4.6 Serwer centralny i przebieg symulacji](#46-serwer-centralny-i-przebieg-symulacji)
- [4.7 Interfejs REST API](#47-interfejs-rest-api)
- [4.8 Interfejs operatora](#48-interfejs-operatora)
  - [4.8.1 Widok symulacji](#481-widok-symulacji)
  - [4.8.2 Widok konfiguracji](#482-widok-konfiguracji)
  - [4.8.3 Widok projektowania magazynu](#483-widok-projektowania-magazynu)
  - [4.8.4 Widok zleceń](#484-widok-zleceń)
  - [4.8.5 Widoki treningu, ewaluacji i wykresów](#485-widoki-treningu-ewaluacji-i-wykresów)
- [4.9 Moduł trenowania sieci neuronowych](#49-moduł-trenowania-sieci-neuronowych)
  - [4.9.1 Obserwacja i architektury sieci](#491-obserwacja-i-architektury-sieci)
  - [4.9.2 Algorytm uczenia, eksploracja i nagroda](#492-algorytm-uczenia-eksploracja-i-nagroda)
  - [4.9.3 Kolejność odwiedzania punktów i solver TSP](#493-kolejność-odwiedzania-punktów-i-solver-tsp)
- [4.10 Ewaluacja i metryki](#410-ewaluacja-i-metryki)
- [4.11 Format nazw modeli i plików wynikowych](#411-format-nazw-modeli-i-plików-wynikowych)
- [4.12 Testy](#412-testy)
- [4.13 Napotkane trudności i korekty względem projektu](#413-napotkane-trudności-i-korekty-względem-projektu)
- [4.14 Wartość dodana](#414-wartość-dodana)
- [4.15 Stan prac na koniec raportowanego okresu](#415-stan-prac-na-koniec-raportowanego-okresu)
- [4.16 Podsumowanie](#416-podsumowanie)

---

## 4.1 Plan prac

Plan prac ustalono na podstawie projektu systemu, wykorzystując zaplanowany w podrozdziale 2.3 podział na komponenty oraz podział oprogramowania na pakiety opisany w podrozdziale 3.2.1. Prace podzielono na etapy odpowiadające tym komponentom, z zachowaniem zależności między nimi: najpierw środowisko magazynowe i środowisko treningowe, następnie modele decyzyjne, a na końcu serwer, obsługa zleceń i interfejs operatora.

Przyjęto następującą kolejność prac:

1. **Środowisko magazynowe** (pakiet Warehouse). Odwzorowanie magazynu jako siatki pól, zdefiniowanie typów pól, stosów pojemników, depotów wejściowych i wyjściowych oraz formatu JSON mapy. Zapis stanu magazynu do pliku, tak aby zawartość stosów mogła zostać odtworzona po ponownym uruchomieniu.
2. **Środowisko treningowe i moduł trenowania sieci neuronowych** (pakiet Training). Przygotowanie środowiska zgodnego z biblioteką Gymnasium, obserwacji robota, funkcji nagrody, algorytmu DQN, architektur MLP, CNN oraz grafowej sieci z mechanizmem atencji, a także ewaluacji i zapisu wyników.
3. **Roboty mobilne i moduł sterowania** (pakiet Robots). Reprezentacja robota, wprowadzanie i wyprowadzanie z magazynu, interakcja ze stosem pojemników, budowanie obserwacji, wybór akcji przez wytrenowany model oraz kontrola kolizji i zakleszczeń.
4. **Moduł obsługi zleceń** (pakiet Orders). Przyjęcie zlecenia, podział na zadania składowania i pobierania, rezerwacja miejsc i pojemników, przydział robotów, anulowanie zleceń.
5. **Serwer centralny i przebieg symulacji** (pakiet Simulation). Synchronizacja ticków, wczytanie konfiguracji, start, pauza, wznowienie i zatrzymanie symulacji z bezpiecznym wyprowadzeniem robotów.
6. **Interfejs REST API** (pakiet Api). Endpointy dodawania zlecenia, odczytu statusu zlecenia oraz odczytu stanu magazynu, zgodnie z projektem z podrozdziału 3.3.1.
7. **Interfejs operatora** (pakiet Web). Aplikacja przeglądarkowa z widokami symulacji, konfiguracji, projektowania magazynu, zleceń, treningu, ewaluacji i wykresów, zgodnie z projektem z podrozdziału 3.5.
8. **Integracja, testy i korekty.** Połączenie komponentów, weryfikacja przypadków użycia z podrozdziału 3.1.2, uzupełnienie testów automatycznych oraz opisanie odstępstw od projektu.

Plan zakładał, że moduł trenowania powstanie jako pierwszy działający fragment systemu, ponieważ od jakości modeli zależy późniejsze sterowanie robotami w symulacji magazynowej. Taka kolejność wynika z koncepcji opisanej w podrozdziale 2.5: moduł sterowania robotami ma korzystać z modelu uczenia ze wzmocnieniem, a nie z klasycznego planera tras. Z tego powodu wczesne prace, prowadzone od kwietnia 2026 r., dotyczyły głównie środowiska treningowego, treningu modeli MLP i CNN oraz zbierania wyników ewaluacji. Właściwa implementacja systemu magazynowego, zgodna z pakietami z podrozdziału 3.2.1, rozpoczęła się w połowie grudnia 2026 r.

> **[ZRZUT EKRANU]** struktura katalogów repozytorium z pakietami `src/warehouse`, `src/robots`, `src/orders`, `src/simulation`, `src/training`, `src/web` oraz katalogiem `tests`

## 4.2 Przebieg prac

Prace prowadzono iteracyjnie. Po zakończeniu kolejnego fragmentu uruchamiano symulację albo trening, zapisywano obserwacje i poprawiano wcześniejsze decyzje, gdy okazywały się niewystarczające. Notatki z tych korekt gromadzono w pliku `implementation_notes.txt`. Historia zmian w repozytorium pozwala odtworzyć kolejność etapów.

Od 14 kwietnia 2026 r. przygotowywano środowisko treningowe. 24 kwietnia powstało podstawowe środowisko siatkowe, a w kolejnych tygodniach dodano obsługę wielu agentów, pierwszą sieć wieloagentową, mechanizm wyprowadzania zablokowanych robotów, metryki, wizualizację ścieżek oraz przejście na wprowadzanie robotów przez depot. W maju i czerwcu trenowano sieci MLP i CNN oraz rozwijano skrypty eksperymentów. Od lipca do listopada zapisywano kolejne serie wyników treningu, wyszukiwanie hiperparametrów i modyfikacje obserwacji, w tym kodowanie pozycji oraz opcjonalne porządkowanie punktów zadania solverem TSP. 12 grudnia 2026 r. rozpoczęto prace nad architekturą grafową.

Implementację systemu magazynowego rozpoczęto 14–15 grudnia 2026 r. od refaktoryzacji i pierwszych klas bazowych. 18 grudnia powstały klasy systemu oraz konfiguracja treningu. 19 grudnia dodano widoki magazynu i konfiguracji, 22 grudnia kolejne elementy aplikacji webowej, 23 grudnia architekturę GAT i poprawki tej architektury, a 24 grudnia widoki ewaluacji i wykresów. 25 grudnia enkoder GAT dopasowano do projektu: widok agenta centralnego przetwarza CNN, sąsiad nie dostaje lokalnego widoku, a cechy krawędzi obejmują także położenie celu sąsiada. Interfejs REST API przygotowano równolegle z końcowymi pracami nad aplikacją.

W trakcie prac przyjęto zasadę, że środowisko treningowe i system magazynowy współdzielą sposób obserwacji robota, układ akcji oraz reguły kolizji, natomiast różnią się celem ruchu. W treningu robot realizuje sekwencję losowych punktów. W magazynie robot realizuje konkretne zadanie składowania albo pobrania pojemnika, z uwzględnieniem stosu i rezerwacji pól.

## 4.3 Środowisko magazynowe

Zgodnie z założeniami z podrozdziału 2.1 przestrzeń magazynowa została odwzorowana jako dwuwymiarowa siatka. Współrzędne pola zapisuje się jako parę `(x, y)`, przy czym oś `y` rośnie w dół, tak samo jak w środowisku treningowym. Dzięki temu model wytrenowany na siatce 20 × 20 otrzymuje obserwację zbudowaną w tym samym układzie współrzędnych, którego używa symulacja.

Implementację umieszczono w pakiecie `warehouse`. Klasa `WarehouseMap` przechowuje wymiary mapy oraz indeksy pól specjalnych. Klasa `Warehouse` zarządza mapą, robotami obecnymi na siatce, katalogiem pojemników, rezerwacjami miejsc i budowaniem obserwacji. Typy pól odwzorowano klasami `FloorCell`, `ObstacleCell`, `StorageCell` i `Depot`, zgodnie z diagramem klas z podrozdziału 3.2.2. Pole przejezdne nie jest zapisywane w pliku mapy. Brak wpisu dla danej pozycji oznacza `FloorCell`.

Pole składowania jest pionowym stosem o określonej pojemności maksymalnej, zgodnie z opisem komponentu środowiska w podrozdziale 2.3. Pojemniki odkłada się na wierzch stosu i zdejmuje z wierzchu. Aby pobrać pojemnik leżący niżej, robot musi najpierw zdjąć pojemniki leżące nad nim i odłożyć je na inne wolne pole. Klasa `StorageCell` przechowuje listę pojemników od dołu do góry, liczbę wolnych poziomów oraz liczbę zarezerwowanych miejsc. Rezerwacja jest potrzebna, ponieważ kilka robotów może jednocześnie planować odłożenie pojemnika na to samo pole.

Depot opisuje typ pola: wejście albo wyjście. Wprowadzaniem robotów do magazynu i wyprowadzaniem ich z magazynu zarządza `RobotManager`, zgodnie z diagramem klas z podrozdziału 3.2.2.

Pojemnik opisują identyfikator, etykieta i masa. Dwa pojemniki uznaje się za równe, gdy mają ten sam identyfikator. Etykieta jest nazwą widoczną dla operatora i dla zewnętrznego systemu zleceń. Masa jest przechowywana, lecz w obecnej wersji nie wpływa na czas operacji ani na wybór pola.

### 4.3.1 Format pliku mapy

Mapa magazynu jest składowana w pliku JSON. Format opracowano samodzielnie, tak aby plik był czytelny i aby można było odtworzyć układ pól oraz zawartość stosów. Plik zawiera:

- `width` i `height` — wymiary siatki,
- `obstacles` — lista przeszkód, każda z polem `pos`,
- `storage_cells` — lista pól składowania, każde z polami `pos`, `max_capacity` i `containers`,
- `depots` — lista depotów, każde z polami `pos` i `depot_type` o wartości `INPUT` albo `OUTPUT`.

Pojemnik w pliku ma postać obiektu z polami `id`, `label` i `weight`. Przykładowy fragment pola składowania z mapy `warehouse_20x20.json`:

```json
{
    "pos": [0, 3],
    "max_capacity": 14,
    "containers": [
        {"id": 5, "label": "SKU-05", "weight": 10},
        {"id": 7, "label": "SKU-07", "weight": 10}
    ]
}
```

Przy wczytywaniu sprawdzane jest, czy każde pole leży wewnątrz magazynu i czy żadna pozycja nie została zdefiniowana dwa razy. Przy zapisie dane są najpierw zapisywane do pliku tymczasowego, a następnie plik docelowy jest zastępowany. Zmniejsza to ryzyko pozostawienia uszkodzonego pliku, gdy zapis zostanie przerwany.

W projekcie, w opisie komponentu środowiska z podrozdziału 2.3, założono cykliczny zapis całego stanu systemu do pliku JSON, obejmujący także postęp zadań. W implementacji zapis do pliku mapy następuje po każdej zmianie zawartości stosu, czyli po zdjęciu albo odłożeniu pojemnika. Zapisywana jest mapa wraz z pojemnikami. Kolejka zleceń, zadania w toku i położenia robotów pozostają w pamięci procesu. Po ponownym uruchomieniu odtwarzana jest zawartość magazynu, natomiast niezakończone zlecenia trzeba dodać ponownie. Korekta wynika z tego, że stan zleceń zależy od aktualnie działających robotów i od ticka symulacji, a odtworzenie go w połowie operacji wymagałoby osobnego formatu migawki. Zachowano natomiast cel projektu: utrata zawartości stosów po restarcie aplikacji została ograniczona przez zapis mapy.

Mapy znajdują się w katalogu `src/simulation/maps`. Przygotowano między innymi mapę `warehouse_20x20.json`, mapę `small.json` używaną w testach oraz mapę `paint_demo.json`. Ścieżka aktywnej mapy jest zapisana w pliku konfiguracyjnym.

> **[ZRZUT EKRANU]** fragment pliku `maps/warehouse_20x20.json` z polami `storage_cells` i `depots`

### 4.3.2 Obserwacja robota w magazynie

Obserwację buduje klasa `Warehouse` metodą `get_observation`. Format obserwacji odpowiada projektowi z podrozdziału 3.4.1. Lokalny widok jest tensorem o wymiarach `C × H × W`, gdzie `H` i `W` są równe rozmiarowi okna obserwacji, a robot znajduje się w centrum okna. Kanały mają kodowanie zero-jedynkowe:

- kanał 0 — przeszkody i pola poza magazynem,
- kanał 1 — pozycje pozostałych robotów,
- kanał 2 — pozycje celów pozostałych robotów, jeżeli cel leży w zasięgu okna,
- kanał 3 — pozycja własnego celu, jeżeli model korzysta z czterech kanałów.

Wektor dodatkowych cech zawiera znormalizowany kierunek do celu. W zależności od konfiguracji modelu wektor może zostać rozszerzony o kodowanie pozycji modulo oraz o znormalizowane współrzędne robota. Te rozszerzenia powstały podczas eksperymentów z obserwacją i są zapisane w nazwie pliku modelu.

Podczas implementacji obserwacji w magazynie dodano regułę, której projekt nie opisywał osobno. Pola w promieniu 2 od depotu wyjściowego są dla robota, który nie wychodzi z magazynu, oznaczane w kanale przeszkód jako niedostępne. Ta sama strefa obowiązuje w środowisku treningowym. Robot, który już znajduje się w strefie, widzi ją normalnie, aby mógł z niej wyjść po zmianie celu. Bez tej reguły model mógłby kierować robota na pola przeznaczone dla jednostek opuszczających magazyn.

Obliczanie widoku przyspieszono przez jednorazowe przygotowanie siatek przeszkód i robotów dla całego kroku. Okno obserwacji jest następnie wycinane z gotowej siatki. Rozwiązanie przeniesiono z prac nad środowiskiem treningowym, gdzie koszt budowania obserwacji był widoczny przy dużej liczbie robotów.

## 4.4 Roboty mobilne i sterowanie ruchem

Robot mobilny jest reprezentowany klasą `DeliveryRobot`. Stan robota obejmuje identyfikator, położenie, następne pole, status, przewożony pojemnik, cel, typ celu, zarezerwowane pole odłożenia, przypisane zadanie oraz licznik czasu zajętości. Robot może jednocześnie przewozić jeden pojemnik, zgodnie z założeniem z podrozdziału 2.3.

Status robota zapisano jako typ wyliczeniowy `RobotStatus`: `INACTIVE`, `MOVING`, `WAITING`, `ENTERING`, `LEAVING`, `PICKING`, `DROPPING`. W notatkach implementacyjnych odnotowano przejście ze statusów tekstowych na ten typ wyliczeniowy, aby stan robota był jednoznaczny w logice symulacji i w danych wysyłanych do interfejsu.

Czas operacji jest liczony w tickach. Domyślny tick trwa 0,1 s, zgodnie z założeniem pakietu Simulation z podrozdziału 3.2.1. Czasy ruchu, oczekiwania, wejścia, wyjścia oraz interakcji z półką pochodzą z konfiguracji. Czas pobrania albo odłożenia pojemnika wynosi:

```text
czas bazowy + liczba wolnych poziomów nad pojemnikiem × czas zależny od poziomu
```

Odpowiada to projektowi widoku konfiguracji z podrozdziału 3.5, w którym operator ustawia bazowy czas interakcji z półką oraz dodatkowy czas zależny od poziomu.

### 4.4.1 Przebieg zadania

Klasa `RobotManager` prowadzi robota przez zadanie. Zadanie `STORE` przebiega następująco: robot wchodzi do magazynu z pojemnikiem, jedzie do zarezerwowanego pola składowania, odkłada pojemnik i wychodzi najbliższym depotem wyjściowym. Zadanie `RETRIEVE` przebiega następująco: robot wchodzi bez pojemnika, jedzie do pola, na którym pojemnik leży najpłycej, zdejmuje pojemniki blokujące i odkłada je gdzie indziej, pobiera właściwy pojemnik i wychodzi z magazynu.

Pole pobrania wybierane jest tak, aby pojemnik był jak najmniej zakopany. Przy równej głębokości wybierane jest pole bliższe robotowi. Pole odłożenia wybierane jest jedną z trzech strategii zapisanych w konfiguracji:

- `RANDOM` — losowe wolne pole,
- `CLOSEST` — najbliższe wolne pole,
- `EVENLY` — najbliższe pole spośród pól o najmniejszym zapełnieniu.

W podrozdziale 2.4 założono, że pojemniki zasłaniające pojemnik pobierany będą odkładane tak, aby pozostałe roboty mogły kontynuować swoje zadania. Założono też, że kolejny robot wejdzie do magazynu dopiero wtedy, gdy znane będą cele robotów już pracujących. W implementacji robot otrzymuje zadanie z kolejki dopiero wtedy, gdy wolny jest depot wejściowy. W tej chwili znane są pola pobrania robotów, które już są w magazynie. Przy wyborze pola odłożenia system pomija właśnie te pola. Pojemnik zdjęty ze stosu trafia więc na inne wolne pole niż pole, z którego inny robot ma jeszcze pobrać pojemnik. Ten mechanizm zastępuje planowanie tras wszystkich robotów przed rozpoczęciem przekładania.

Po dojściu do celu robot rozpoczyna interakcję. Po jej zakończeniu `RobotManager` ustala następny cel. Jeżeli pojemnik zadania `RETRIEVE` został w międzyczasie przeniesiony, cel pobrania jest uznawany za nieaktualny i wyznaczany ponownie.

### 4.4.2 Wybór ruchu i unikanie kolizji

Moduł sterowania robotami opisany w podrozdziale 2.3 ma wyznaczać kolejny ruch na podstawie obserwacji i sprawdzać, czy ruch nie doprowadzi do kolizji. W implementacji odpowiada za to współpraca klas `RobotManager` i `DecisionManager`.

`DecisionManager` wczytuje plik modelu `.pth` wskazany w konfiguracji. Architekturę i hiperparametry odtwarza z nazwy katalogu i nazwy pliku. Przykładowo katalog `CNN_k3c16p1MLP_256` oznacza warstwę splotową o jądrze 3, 16 kanałach i paddingu 1 oraz warstwę gęstą z 256 neuronami. Nazwa pliku `v9_r60_u10_l500000_s16384_b30_g0950_t4000_d0995_4dims4.pth` koduje między innymi rozmiar okna obserwacji, liczbę robotów w treningu, interwał aktualizacji sieci docelowej, pojemność bufora, rozmiar batcha, liczbę batchy, współczynnik gamma, limit kroków i zanik eksploracji. Model działa na procesorze w trybie ewaluacji.

Dla każdego robota gotowego do decyzji budowana jest obserwacja, a sieć zwraca pięć wartości Q. Wybierana jest akcja o najwyższej wartości. Kolejność akcji jest stała: `UP`, `RIGHT`, `DOWN`, `LEFT`, `WAIT`.

Przed wykonaniem ruchu lista robotów jest tasowana. Ruch jest dopuszczalny, gdy pole docelowe leży w magazynie, nie jest przeszkodą, nie jest zajęte przez innego robota i nie należy do strefy wyjścia, chyba że robot właśnie wychodzi albo znajduje się już w tej strefie. Niedozwolony ruch jest zamieniany na oczekiwanie. Robot zajmuje zarówno pole bieżące, jak i pole następne, aż ruch się zakończy. Dzięki temu dwa roboty nie mogą wejść na to samo pole w trakcie przejazdu.

Wykrywanie zakleszczenia przeniesiono ze środowiska treningowego. Robot zapisuje historię ostatnich sześciu pozycji. Jeżeli w tym oknie wystąpiły co najwyżej dwie różne pozycje, robot jest uznawany za zablokowanego i wykonuje losową akcję. Rozwiązanie jest celowo proste: ma przerwać oscylację albo stanie w miejscu, bez budowy osobnego planera odblokowującego.

### 4.4.3 Sterowanie ręczne

Projekt przypadku użycia z tabeli 17 przewidywał przełączenie robota w tryb ręczny i wskazanie pola docelowego. W implementacji operator może dodatkowo zażądać pobrania albo odłożenia pojemnika po dojściu robota do wskazanego pola. Ruch w trybie ręcznym nadal wyznacza sieć neuronowa, a kontrola kolizji pozostaje aktywna. Operator wskazuje cel, natomiast kolejny krok wykonuje ten sam moduł sterowania, który obsługuje roboty autonomiczne. Przy zatrzymaniu symulacji sterowanie ręczne jest zwalniane, aby wszystkie roboty mogły opuścić magazyn.

> **[ZRZUT EKRANU]** widok Simulation z zaznaczonym robotem, informacją o celu i przełącznikiem trybu ręcznego

## 4.5 Obsługa zleceń

Moduł obsługi zleceń zrealizowano w pakiecie `orders`, zgodnie z diagramem klas z podrozdziału 3.2.2. Zlecenie przychodzące, `IncomingOrder`, zawiera listę pojemników do składowania i listę pojemników do pobrania. `OrderManager` dzieli zlecenie na zadania. Każde zadanie dotyczy jednego pojemnika i ma typ `STORE` albo `RETRIEVE`. Zadania trafiają do `TaskManager`, który przydziela je wolnym robotom.

Przy przyjęciu zlecenia system sprawdza, czy zlecenie zawiera co najmniej jeden pojemnik, czy w magazynie jest dość wolnych miejsc na pojemniki wchodzące oraz czy żądane pojemniki są dostępne do pobrania. Po pozytywnej walidacji miejsca i pojemniki są rezerwowane od razu. Zlecenie oczekujące w kolejce ma więc zagwarantowaną wykonalność w chwili aktywacji. Kody błędów wewnętrznych to `-1` dla pustego zlecenia, `-5` dla braku miejsca i `-10` dla braku pojemników.

Zlecenie ma status `QUEUED`, `IN_PROGRESS`, `COMPLETED` albo `CANCELED`. W notatkach implementacyjnych zapisano, że status zlecenia powinien być typem wyliczeniowym, a metoda anulowania powinna zwracać wartość logiczną. Obie korekty zostały wprowadzone.

`TaskManager` przechowuje wszystkie zadania w słowniku, bez osobnych kolekcji zadań aktywnych i zamkniętych. Status zadania wystarcza do rozróżnienia tych grup. Zamiast metody zwracającej status zadania pozostawiono sprawdzenie, czy zadanie zostało ukończone. Kolejny cel robota wyznacza `RobotManager`. W opisie diagramu klas z podrozdziału 3.2.2 `TaskManager` miał wyznaczać kolejne punkty magazynu. W implementacji `TaskManager` kolejkuje zadania i uruchamia przydział robota, a `RobotManager` prowadzi robota między kolejnymi polami.

Aktywacja zleceń jest sekwencyjna: kolejne zlecenie staje się aktywne, gdy `TaskManager` nie ma już zadań oczekujących na przydział. Wewnątrz aktywnego zlecenia zadania są przydzielane w miarę dostępności robotów i wolnych depotów wejściowych. Zlecenie uznaje się za ukończone, gdy wszystkie jego zadania mają status `COMPLETED`.

Anulowanie zlecenia oczekującego zwalnia rezerwacje i oznacza zadania jako anulowane. Anulowanie zlecenia w toku zleca `RobotManager` wyprowadzenie robotów. Robot, który jeszcze się porusza, odkłada przewożony pojemnik do magazynu i wychodzi. Robot, który rozpoczął już wyjście, kończy wyjście. Przy anulowaniu zadania `RETRIEVE`, zanim pojemnik został pobrany, rezerwacja pojemnika jest zwalniana. Przy zadaniu `STORE` zarezerwowane miejsce pozostaje zajęte, ponieważ pojemnik i tak trafi do magazynu albo zostanie odłożony przy wyprowadzaniu robota.

Do testów i demonstracji dodano generator losowych zleceń. Generator tworzy zlecenia ze średnią częstością zadaną liczbą zleceń na minutę. W aplikacji webowej generator jest domyślnie włączony ze średnią 30 zleceń na minutę, aby po uruchomieniu symulacji na mapie od razu pojawiał się ruch. Projekt nie przewidywał osobnego generatora, ponieważ zakładał dopływ zleceń z interfejsu operatora i z zewnętrznego systemu. Generator pozostał narzędziem pomocniczym i może zostać wyłączony.

## 4.6 Serwer centralny i przebieg symulacji

Serwer centralny z podrozdziału 2.3 w implementacji składa się z klasy `SimulationManager` oraz aplikacji Dash, która udostępnia interfejs operatora i API. `SimulationManager` jest jedynym punktem sterowania przebiegiem symulacji. Przechowuje magazyn, menedżer robotów, menedżer zadań i menedżer zleceń. Wszystkie publiczne metody są zabezpieczone blokadą wielobieżną, ponieważ tick symulacji, żądania API i callbacki interfejsu mogą wystąpić równolegle.

W każdym ticku `SimulationManager` wywołuje `execute_tick` menedżera robotów, ewentualnie dodaje zlecenia z generatora, a następnie wywołuje `execute_tick` menedżera zleceń. Kolejność jest istotna: najpierw roboty kończą trwające operacje i podejmują decyzje ruchu, potem zlecenia sprawdzają ukończenie zadań i przydzielają nowe roboty.

Stany symulacji to `STOPPED`, `ACTIVE`, `PAUSED` i `STOPPING`. Start, pauza i wznowienie odpowiadają przypadkom użycia z tabel 5, 7 i 8. Zatrzymanie zrealizowano zgodnie z tabelą 6: po poleceniu Stop system anuluje otwarte zlecenia i kieruje roboty do depotów wyjściowych. Status `STOPPING` trwa do chwili, gdy ostatni robot opuści magazyn. W tym czasie start, pauza i wznowienie nie przerywają wyprowadzania.

Przy starcie aplikacji oraz po zapisie ustawień, gdy symulacja jest zatrzymana, serwer wczytuje mapę, konfigurację i model. Zmiana maksymalnej liczby robotów, strategii rozmieszczania, mapy albo sieci neuronowej obowiązuje od tego wczytania. Konfiguracja jest zapisywana w pliku `src/simulation/config.json`. Plik zawiera między innymi:

- `WAREHOUSE_PATH` — ścieżka mapy,
- `NEURAL_NETWORK_FOLDER` i `NEURAL_NETWORK_FILE` — wybrany model,
- `TRAINING_GRID_SIZE` — rozmiar siatki, na której trenowano model,
- `MAX_ROBOTS` — maksymalna liczba robotów,
- `PLACEMENT_STRATEGY` — strategia wyboru pola odłożenia,
- `TICK_TIME`, `MOVE_TIME`, `WAIT_TIME`, `TIME_TO_ENTER`, `TIME_TO_LEAVE`,
- `BASE_SHELL_INTERACTION_TIME` i `PER_LEVEL_SHELL_INTERACTION_TIME`.

Nieznany klucz w pliku konfiguracji powoduje błąd. Brakujące klucze są uzupełniane wartościami domyślnymi. Zapis następuje przy każdej zmianie ustawienia.

## 4.7 Interfejs REST API

Interfejs REST API zaimplementowano zgodnie z projektem z podrozdziału 3.3.1. Trasy są rejestrowane na serwerze Flask, który stanowi podstawę aplikacji Dash. Dane są wymieniane w formacie JSON przez HTTP.

Udostępnione endpointy:

| Metoda | Ścieżka | Opis |
| --- | --- | --- |
| `POST` | `/api/orders` | dodanie zlecenia |
| `GET` | `/api/orders/{id}` | odczyt statusu zlecenia |
| `GET` | `/api/warehouse` | odczyt listy pojemników znajdujących się w magazynie |

Treść żądania dodania zlecenia zawiera listy `containers_to_import` i `containers_to_export`. Nazwy list zachowano zgodnie z projektem API. Wewnątrz systemu odpowiadają im operacje składowania i pobrania. Przykład:

```json
{
  "containers_to_import": ["Pojemnik A", "Pojemnik B"],
  "containers_to_export": ["Pojemnik C", "Pojemnik D"]
}
```

Po poprawnym przyjęciu serwer zwraca kod `201` i identyfikator zlecenia, na przykład `{"order_id": 15}`. Niepoprawne dane dają kod `400` i komunikat w polu `error`. Błąd wewnętrzny daje kod `500`.

Odczyt zlecenia zwraca kod `200` oraz obiekt z polami `order_id`, `status`, `completed_tasks` i `total_tasks`, na przykład `{"order_id": 15, "status": "IN_PROGRESS", "completed_tasks": 2, "total_tasks": 3}`. Status przyjmuje jedną z wartości `QUEUED`, `IN_PROGRESS`, `COMPLETED`, `CANCELED`. Brak zlecenia daje kod `404`.

Odczyt magazynu zwraca kod `200` i listę etykiet pojemników aktualnie leżących na stosach, na przykład `["Pojemnik A", "Pojemnik B", "Pojemnik C"]`. Jeżeli ten sam typ pojemnika występuje kilka razy, etykieta pojawia się na liście wielokrotnie.

Odpowiedź o statusie zlecenia obejmuje liczbę wykonanych zadań i całkowitą liczbę zadań, zgodnie z tabelą 10 i przykładem z podrozdziału 3.3.1. Te same liczniki są widoczne operatorowi w widoku zleceń.

W opisie przypadku użycia z tabeli 11 przewidziano, że system zleceń otrzyma listę pojemników wraz z opisami oraz liczbę dostępnych miejsc składowania. Endpoint `GET /api/warehouse` zwraca listę etykiet, zgodnie z przykładem z podrozdziału 3.3.1. W widoku symulacji operator może wyszukać pojemnik po etykiecie i zobaczyć jego ilość, a na mapie widoczne jest zapełnienie i pojemność każdego pola składowania.

Pojemnik do składowania może zostać utworzony na podstawie etykiety, jeżeli magazyn nie zna jeszcze takiego pojemnika. Pojemnik do pobrania musi być znany i dostępny. Etykieta może być także zapisem identyfikatora liczbowego.

Komunikację operatora z serwerem zrealizowano callbackami biblioteki Dash, zgodnie z korektą opisaną już w podrozdziale 3.3.2. We wczesnej koncepcji z podrozdziału 2.2 zakładano osobne połączenie WebSocket do przesyłania stanu symulacji. W specyfikacji zrezygnowano z tego mechanizmu na rzecz komponentu `dcc.Interval`. Implementacja stosuje to rozwiązanie: przeglądarka cyklicznie odpytuje serwer o stan, a serwer zwraca położenia robotów, stan stosów i metryki. Trening i ewaluacja działają w osobnych wątkach, aby interfejs pozostawał dostępny w czasie dłuższych obliczeń.

> **[ZRZUT EKRANU]** odpowiedź narzędzia curl albo klienta HTTP na `POST /api/orders` oraz `GET /api/orders/{id}`

## 4.8 Interfejs operatora

Interfejs operatora wykonano jako aplikację webową w bibliotece Dash. Aplikacja jest uruchamiana poleceniem `uv run python -m web.app` i jest dostępna pod adresem http://127.0.0.1:8050/. Widoki odpowiadają projektowi z podrozdziału 3.5. Zarejestrowano strony:

| Widok | Ścieżka |
| --- | --- |
| Simulation | `/` |
| Configuration | `/configuration` |
| Warehouse | `/warehouse` |
| Orders | `/orders` |
| Training | `/training` |
| Evaluation | `/evaluation` |
| Plots | `/plots` |

W pasku nawigacji wyświetlane jest bieżące obciążenie procesora, pamięci RAM, procesora graficznego i pamięci VRAM. Funkcja ta nie występowała w projekcie. Dodano ją, ponieważ trening i ewaluacja mogą długo obciążać komputer, a operator powinien widzieć, czy obliczenia nadal trwają.

> **[ZRZUT EKRANU]** pasek nawigacji aplikacji z zakładkami i podglądem obciążenia CPU, RAM, GPU i VRAM

### 4.8.1 Widok symulacji

Widok symulacji pokazuje mapę magazynu, roboty, depoty, przeszkody, pola składowania i strefę wyjścia. Mapa jest rysowana jako wykres. Położenie robota w trakcie ruchu jest interpolowane, aby przejazd między polami był widoczny płynnie. Po prawej stronie znajdują się statystyki: wydajność ruchu, przepustowość w zadaniach na minutę, stan symulacji, zegar oraz przyciski Start, Stop, Pause i Resume.

Wydajność ruchu w widoku symulacji jest liczona jako stosunek czasu przejazdu wynikającego z odległości Manhattan do rzeczywistego czasu ruchu i oczekiwania. Czas wejścia, wyjścia, pobrania i odłożenia nie wchodzi do tej miary. Jest to miara bieżącego przebiegu symulacji magazynowej. Metryka ewaluacji modeli, opisana w podrozdziale 4.10, jest liczona w środowisku treningowym.

Operator może włączyć albo wyłączyć losowe generowanie zleceń, wybrać robota, zobaczyć jego cel i przełączyć tryb sterowania. Wyszukiwanie pojemnika pozwala sprawdzić, ile sztuk danego typu znajduje się w magazynie.

> **[ZRZUT EKRANU]** widok Simulation podczas aktywnej symulacji, z mapą, robotami, statystykami i przyciskami sterowania

> **[ZRZUT EKRANU]** widok Simulation po wybraniu robota i wskazaniu pola w trybie ręcznym

### 4.8.2 Widok konfiguracji

Widok konfiguracji pozwala ustawić mapę magazynu, maksymalną liczbę robotów, strategię rozmieszczania pojemników, model sieci neuronowej oraz czasy operacji. Zapis jest możliwy, gdy symulacja nie jest aktywna. Po zapisie ustawienia trafiają do pliku `config.json`. Część zmian, w tym mapa i model, wymaga resetu symulacji.

> **[ZRZUT EKRANU]** widok Configuration z wybraną mapą, liczbą robotów, modelem i czasami operacji

### 4.8.3 Widok projektowania magazynu

Widok Warehouse pozwala utworzyć mapę o zadanych wymiarach, zmienić typ pola, ustawić pojemność pola składowania, zapisać mapę i wczytać mapę z katalogu `maps` na serwerze. Maksymalny bok mapy w edytorze wynosi 60 pól. Nowa mapa składa się z pól przejezdnych. Zapis i odczyt korzystają z formatu JSON opisanego w podrozdziale 4.3.1.

Zapis i odczyt odpowiadają tabelom 3 i 4. Operator podaje nazwę przy zapisie i wybiera mapę z listy plików dostępnych na serwerze.

> **[ZRZUT EKRANU]** widok Warehouse z mapą w trakcie edycji, widocznymi typami pól i panelem zapisu

### 4.8.4 Widok zleceń

Widok Orders pokazuje listę zleceń z identyfikatorem, statusem i postępem realizacji. Operator może rozwinąć zlecenie, zobaczyć etykiety pojemników wchodzących i wychodzących, dodać zlecenie oraz anulować zlecenie oczekujące albo będące w toku. Formularz dodawania przyjmuje etykiety pojemników. Przed zapisaniem wyświetlane jest podsumowanie. Błąd walidacji, na przykład brak miejsca albo brak pojemnika, jest pokazywany w formularzu.

> **[ZRZUT EKRANU]** widok Orders z listą zleceń i widocznym postępem realizacji

> **[ZRZUT EKRANU]** formularz dodawania zlecenia z listami pojemników do składowania i pobrania

> **[ZRZUT EKRANU]** potwierdzenie anulowania zlecenia

### 4.8.5 Widoki treningu, ewaluacji i wykresów

Widok Training pozwala wybrać mapę, ustawić parametry środowiska i hiperparametry oraz złożyć architekturę z bloków MLP, CNN i GNN. Blok GNN zawiera osobną sekcję Central CNN, warstwy agenta centralnego i sąsiada, liczbę głowic, rozmiar atencji oraz warstwę wyjściową. Trening działa w tle. Operator widzi kolejkę zadań, postęp i może zatrzymać bieżące uczenie. Po treningu można od razu uruchomić ewaluację.

Widok Evaluation pozwala wybrać wytrenowane modele, liczbę procesów i liczbę symulacji. Domyślny zakres liczby robotów to od 10 do 100 ze skokiem 5, zgodnie z projektem z podrozdziału 3.4.3. Operator może też podać własną listę liczb robotów. Postęp pokazuje liczbę wykonanych konfiguracji. Ewaluację można zatrzymać, a procesy robocze są wtedy kończone.

Widok Plots pozwala wybrać modele i narysować przepustowość, wydajność albo obie metryki, zgodnie z tabelą 23. Wykres jest generowany z zapisanych plików ewaluacji i wyświetlany w aplikacji. Wykres przebiegu treningu jest wyświetlany po wybraniu modelu i użyciu przycisku „Show training plot”, zgodnie z tabelą 24.

> **[ZRZUT EKRANU]** widok Training z ustawionymi hiperparametrami i złożoną architekturą sieci

> **[ZRZUT EKRANU]** widok Training w trakcie uczenia, z widocznym postępem

> **[ZRZUT EKRANU]** widok Evaluation z listą modeli, liczbą procesów i postępem ewaluacji

> **[ZRZUT EKRANU]** widok Plots z wykresem przepustowości i wykresem wydajności dla wybranych modeli

## 4.9 Moduł trenowania sieci neuronowych

Moduł trenowania powstał jako pierwszy obszerny fragment prac i był rozwijany równolegle z kolejnymi seriami eksperymentów. Środowisko treningowe `MultiRobotGridEnv` dziedziczy po klasie `Env` z biblioteki Gymnasium, zgodnie z projektem z podrozdziału 3.2.2. Siatka treningowa ma wymiary 20 × 20. Domyślne depoty wejściowe leżą w polach `(0, 0)` i `(19, 0)`, a depoty wyjściowe w polach `(0, 19)` i `(19, 19)`, przy indeksowaniu od zera. Ten sam układ ma mapa `warehouse_20x20.json`: dwa wejścia na krawędzi `y = 0` i dwa wyjścia na krawędzi `y = 19`. W projekcie z podrozdziału 3.4.7 depoty wejściowe mają współrzędne `(1, 1)` i `(1, 20)`, a wyjściowe `(20, 1)` i `(20, 20)`. Różnica obejmuje indeksowanie od zera oraz przypisanie wejść i wyjść do krawędzi mapy.

W jednym epizodzie treningowym roboty mają łącznie zrealizować zadaną liczbę zadań. Każde zadanie polega na odwiedzeniu pięciu punktów. Domyślnie punkty są losowane. Opcjonalnie kolejność punktów może zostać uporządkowana solverem TSP. Robot wchodzi do magazynu, odwiedza kolejne punkty, a po ostatnim punkcie kieruje się do wyjścia. Stosy pojemników nie są w środowisku treningowym modelowane. Trening uczy ruchu między punktami i unikania kolizji. Obsługa stosu należy do systemu magazynowego.

### 4.9.1 Obserwacja i architektury sieci

Obserwacja w środowisku treningowym ma ten sam układ kanałów i ten sam wektor cech, którego używa magazyn. Rozmiar okna obserwacji był dobierany eksperymentalnie. W zapisanych modelach występuje między innymi okno 7 × 7 oraz okno 9 × 9.

Zaimplementowano trzy architektury.

**MLP** przyjmuje spłaszczony widok połączony z wektorem cech dodatkowych i przez warstwy gęste wyznacza pięć wartości Q.

**CNN** przetwarza widok warstwami splotowymi, spłaszcza wynik, łączy go z wektorem cech i przekazuje do warstw gęstych. Ta architektura odpowiada enkoderowi lokalnego otoczenia opisanemu w projekcie i posłużyła jako punkt odniesienia.

**GAT** jest grafową siecią z mechanizmem atencji. Dla wszystkich agentów jednocześnie budowane są reprezentacje centralne i reprezentacje sąsiedzkie. Graf jest pełny: każdy agent może zwrócić uwagę na każdego innego aktywnego agenta. Warstwa atencji ma domyślnie 4 głowice. Reprezentacja agenta centralnego jest łączona z wynikiem atencji i przekazywana do warstwy wyjściowej, która zwraca wartości Q.

Przepływ agenta centralnego odpowiada projektowi z podrozdziału 3.4.2. Lokalny widok przechodzi przez enkoder CNN o tej samej postaci co w sieci CNN: kolejne warstwy `Conv2d` z aktywacją ReLU, a potem spłaszczenie. Wynik konwolucji jest łączony z wektorem cech dodatkowych i przetwarzany przez `central_mlp`. Sąsiad nie otrzymuje lokalnego widoku. Jego `neighbor_mlp` dostaje wyłącznie wektor cech dodatkowych, czyli kierunek do własnego celu i ewentualne kodowanie pozycji.

Cechy krawędzi opisują relację między agentem centralnym a sąsiadem. Dla uporządkowanej pary zapisywane są: różnica współrzędnych `dx`, `dy` do sąsiada, odległość euklidesowa oraz różnica współrzędnych od agenta centralnego do celu sąsiada. Te pięć wartości wpływa na siłę atencji. Wartość przekazywana przez sąsiada pochodzi z jego reprezentacji sąsiedzkiej, a nie z cech krawędzi.

W pierwszej implementacji GAT przyjęto inne kodowanie: każdy agent, także sąsiad, otrzymywał spłaszczony lokalny widok i wektor cech, a krawędź opisywała tylko położenie sąsiada. 25 grudnia 2026 r. kodowanie zmieniono na wariant zgodny z projektem. W notatkach implementacyjnych zapisano też, że do grafu trafiają wszyscy pozostali agenci, również ci spoza lokalnego okna obserwacji. Liczba robotów w treningu jest znana, a identyfikatory agentów można utrzymać na stałej osi. Nieaktywne miejsca są maskowane i nie przekazują wiadomości. Rozwiązanie upraszcza budowę batcha i pozwala sieci uwzględniać roboty, które nie mieszczą się w oknie 7 × 7 albo 9 × 9.

Dla GAT przygotowano osobny bufor doświadczeń. Pojedyncze przejście zapisuje cały graf agentów, a nie tylko obserwację jednego robota: widoki, wektory cech, pozycje, cele i maskę aktywności. Z pozycji i celów odtwarzane są cechy krawędzi przy uczeniu. Identyfikatory agentów pozostają na stałej osi, aby graf bieżący i graf następny były zgodne. Przejścia robotów zablokowanych w danym kroku nie są zapisywane jako wykonana akcja. Dla sieci MLP i CNN stosowany jest bufor przechowujący przejścia pojedynczych agentów.

> **[ZRZUT EKRANU]** fragment kodu klasy GAT z budową cech krawędzi i maską aktywnych agentów, jeżeli w pracy mają być pokazane listingi

### 4.9.2 Algorytm uczenia, eksploracja i nagroda

Uczenie zrealizowano algorytmem DQN. Sieć polityki i sieć docelowa mają ten sam kształt. Sieć docelowa jest aktualizowana co ustaloną liczbę epizodów. Optymalizacja korzysta z błędu różnicy czasowej. Gdy dostępny jest procesor graficzny, trening używa obliczeń na GPU i skalowania gradientu. Zapis modelu następuje w katalogu `src/training/neural_networks/models`, w podkatalogu o nazwie architektury. Co pewną liczbę epizodów wybierany jest najlepszy model w oknie: najpierw według liczby ukończonych zadań, a przy remisie według stosunku czasu optymalnego do czasu rzeczywistego.

Strategia eksploracji jest epsilon-zachłanna. Wartość epsilon maleje wykładniczo. W formularzu treningu domyślne minimum wynosi 0,01, zgodnie z projektem z podrozdziału 3.4.5. W klasie konfiguracji modelu wartość domyślna minimum wynosi 0, a właściwe minimum jest ustawiane przez skrypt eksperymentu albo przez formularz.

Funkcja nagrody została w trakcie eksperymentów zmieniona względem wartości podanych w podrozdziale 3.4.6. W projekcie zapisano karę za krok −0,01, nagrodę za cel +1, karę za ruch niedozwolony −0,20 oraz kształtowanie nagrody proporcjonalne do zmiany odległości, z premią +0,025 · |Δd| za zbliżenie i karą −0,05 · |Δd| za oddalenie. W zaimplementowanym środowisku nagrody wynoszą:

| Zdarzenie | Nagroda |
| --- | --- |
| `WAIT` | −1 |
| `GOOD_DIRECTION` | +1,5 |
| `BAD_DIRECTION` | −6 |
| `COLLISION` | −20 |
| `GOAL` | +100 |

Kara za ruch w złą stronę jest silniejsza niż premia za ruch w dobrą stronę, a osiągnięcie celu ma wyraźnie większą wagę niż pojedynczy krok. Skala została dobrana podczas treningu, gdy wcześniejsze, mniejsze wartości dawały zbyt słaby sygnał przy długich epizodach i dużej liczbie robotów. Oczekiwanie jest karane, aby robot nie zatrzymywał się bez potrzeby. Kolizja obejmuje wyjście poza siatkę, wejście na pole zajęte oraz wejście w strefę wyjścia przez robota, który nie opuszcza magazynu.

W kodzie pozostał fragment nagrody modulo, zależny od reszty z dzielenia współrzędnych. Fragment ten nie jest używany w aktualnej ścieżce obliczania nagrody. Eksperymenty z kodowaniem modulo pozycji pozostały natomiast w nazwach części zapisanych modeli.

Schemat treningowy odpowiada opisowi z podrozdziału 3.4.4. Decyzje są podejmowane osobno dla każdego robota na podstawie jego obserwacji. W przypadku GAT obserwacje wszystkich agentów są przetwarzane wspólnie, ponieważ warstwa atencji potrzebuje całego grafu, ale wyjściem nadal jest osobny wektor wartości Q dla każdego agenta.

### 4.9.3 Kolejność odwiedzania punktów i solver TSP

Projekt w podrozdziale 2.4 przewidywał użycie solvera TSP, gdy kolejność odwiedzania punktów nie jest narzucona przez zadanie. W środowisku treningowym dodano opcjonalną flagę `task_tsp`. Gdy jest włączona, solver biblioteki PyVRP układa kolejność pięciu punktów zadania, zaczynając od depotu wejściowego. Odległość między punktami jest odległością Manhattan. Czas pracy solvera ograniczono do 0,01 s, a ziarno generatora ustawiono na 42, aby wynik był powtarzalny.

W systemie magazynowym zadanie dotyczy jednego pojemnika. Robot ma jeden bieżący cel: pole pobrania, pole odłożenia albo wyjście. Kolejność wielu pojemników w zleceniu wynika z kolejki zadań i z dostępności robotów. Solver TSP nie jest więc wywoływany przy każdym zleceniu magazynowym. Pozostaje elementem środowiska treningowego i eksperymentów z kolejnością punktów. W zapisanych wynikach występuje model trenowany z tą opcją, oznaczony w nazwie fragmentem `tsp`.

## 4.10 Ewaluacja i metryki

Ewaluacja uruchamia wiele symulacji środowiska treningowego dla zadanych liczb robotów. Dla każdej liczby robotów zapisywane są czasy dostaw, średni czas dostawy, średni czas wynikający z odległości Manhattan, wydajność ruchu i przepustowość.

Przepustowość jest liczona jako:

```text
100 / średni czas dostawy × liczba robotów
```

Wynik oznacza średnią przepustowość jednego robota w przeliczeniu na 100 ticków.

Wydajność ruchu jest w pliku ewaluacji zapisana jako:

```text
suma czasów dostawy / suma czasów wynikających z odległości Manhattan
```

Na wykresie wartość jest mnożona przez 100 i opisana jako długość ruchu względem optimum w procentach. Wartość 100% oznacza ruch równie krótki jak trasa Manhattan, a wartość wyższa oznacza, że roboty potrzebowały więcej kroków. W podrozdziale 3.4.3 wydajność opisano jako stosunek najmniejszej możliwej liczby kroków do liczby kroków rzeczywistej, w przedziale od 0 do 100%. W implementacji zachowano tę samą parę wielkości, lecz w odwrotnym stosunku, a wykres pokazuje nadmiar drogi. Przy porównywaniu wyników z opisem projektu trzeba uwzględnić tę różnicę zapisu. Im niższa wartość na wykresie wydajności, tym ruch jest bliższy trasie optymalnej.

Wyniki są zapisywane w plikach JSON w katalogu `src/training/data/eval`, w podkatalogu o nazwie architektury. Nazwa pliku odpowiada nazwie parametrów modelu. Kluczem najwyższego poziomu jest liczba robotów. Zapis jest chroniony blokadą pliku, ponieważ ewaluacja może działać w wielu procesach. Jeżeli dla danej liczby robotów wynik już istnieje, ta konfiguracja jest pomijana. Pozwala to wznowić przerwaną ewaluację.

Przykładowy fragment pliku ewaluacji:

```json
{
    "10": {
        "manhattan_delivery_times": [87.0, 88.44, 83.0],
        "avg_manhattan_delivery_time": 86.15,
        "delivery_times": [120.0, 118.5, 121.2],
        "avg_delivery_time": 119.9,
        "movement_efficiency": 1.39,
        "robot_throughput_per_100ticks": 8.34,
        "view_size": 9
    }
}
```

> **[ZRZUT EKRANU]** fragment pliku JSON z wynikami ewaluacji dla jednej architektury

## 4.11 Format nazw modeli i plików wynikowych

Nazwy modeli są generowane z konfiguracji, aby z samego pliku dało się odtworzyć architekturę i hiperparametry. Katalog opisuje architekturę. Plik opisuje parametry treningu i obserwacji.

Przykłady nazw katalogów:

- `MLP_512` — sieć gęsta z 512 neuronami w warstwie ukrytej,
- `CNN_k3c16p1MLP_256` — warstwa splotowa o jądrze 3, 16 kanałach i paddingu 1 oraz warstwa gęsta z 256 neuronami,
- `GAT_k3c16p1_C256_N256_H4x64_O128` — sieć grafowa z enkoderem splotowym o jądrze 3, 16 kanałach i paddingu 1, warstwą centralną 256, warstwą sąsiedzką 256, czterema głowicami po 64 jednostki i warstwą wyjściową 128.

Przykład nazwy pliku:

```text
v9_r60_u10_l500000_s16384_b30_g0950_t4000_d0995_4dims4.pth
```

Znaczenie kolejnych pól:

- `v9` — okno obserwacji 9 × 9,
- `r60` — 60 robotów w treningu,
- `u10` — aktualizacja sieci docelowej co 10 epizodów,
- `l500000` — pojemność bufora 500000,
- `s16384` — rozmiar batcha 16384,
- `b30` — 30 batchy,
- `g0950` — gamma 0,950,
- `t4000` — limit 4000 kroków,
- `d0995` — zanik eksploracji 0,995,
- dalszy sufiks, na przykład `4dims4`, opisuje wariant obserwacji albo eksperymentu.

Model jest zapisywany jako słownik wag PyTorch. Przy wczytywaniu do symulacji liczba kanałów widoku jest odtwarzana z kształtu pierwszej warstwy wag, a pozostałe parametry z nazwy pliku. Jeżeli nazwa pliku zaczyna się od odtworzonego ciągu parametrów i ma dodatkowy sufiks, sufiks jest zachowywany.

W repozytorium zapisano wiele modeli MLP i CNN wraz z wynikami ewaluacji. Są też wcześniejsze pliki GAT, wytrenowane przed zmianą enkodera z 25 grudnia 2026 r. Ich nazwy katalogów nie zawierają opisu warstw splotowych, na przykład `GAT_C256_N256_H4x256_O256`, i nie odpowiadają obecnej architekturze. Bieżący formularz treningu zapisuje model grafowy pod nazwą zawierającą enkoder CNN. Klasa `DecisionManager`, używana przez symulację magazynową, wczytuje modele MLP i CNN. Nazwa katalogu GAT zaczyna się od `GAT_`, a parser tej klasy odtwarza wyłącznie fragmenty `MLP` i `CNN`. Przy nazwie zawierającej `GNN` zgłasza, że obsługa sieci grafowej nie jest jeszcze podłączona. Trening GAT i sterowanie ruchem w magazynie pozostają rozdzielone. Sieci MLP i CNN pełnią w tej fazie rolę modeli sterujących oraz punktu odniesienia, o którym mowa w podrozdziale 3.4.3.

## 4.12 Testy

Testy automatyczne napisano w bibliotece pytest. Zestaw uruchamia się z katalogu głównego poleceniem `uv run pytest`. Testy korzystają z małej mapy 8 × 8 i z prostego zamiennika sieci, dzięki czemu są szybkie i powtarzalne. Testy oznaczone jako `slow` wczytują model wskazany w konfiguracji i są pomijane, gdy pliku modelu brakuje.

Testy obejmują mapę i pola magazynu, pojemniki, konfigurację, robota, menedżer robotów, menedżer decyzji, zlecenia, generator zleceń, symulację, API zleceń, edytor magazynu, formularze treningu i ewaluacji, kolejkę treningu, kolejkę ewaluacji, widok wykresów oraz podgląd obciążenia zasobów. W dniu przygotowania niniejszego raportu zestaw zawierał 162 testy i wszystkie zakończyły się powodzeniem.

> **[ZRZUT EKRANU]** wynik polecenia `uv run pytest` z komunikatem o zaliczonych testach

## 4.13 Napotkane trudności i korekty względem projektu

W trakcie implementacji część założeń z rozdziałów 2 i 3 trzeba było doprecyzować albo zmienić. Poniżej opisano trudności, które do tego doprowadziły, oraz najważniejsze korekty względem projektu.

**Pierwsza trudność** dotyczyła samego środowiska treningowego. Przy wielu robotach obserwacja budowana osobno dla każdego agenta była kosztowna, a zapis doświadczeń rósł szybko. W odpowiedzi przygotowano bufor przechowujący obserwacje w tablicach o stałym kształcie oraz wspólne siatki, z których wycinane jest okno obserwacji.

**Druga trudność** dotyczyła nagród i obserwacji. Modele zatrzymywały się, krążyły albo wchodziły w strefę wyjścia. Kolejne serie eksperymentów zmieniały skalę nagród, rozmiar okna, liczbę kanałów, kodowanie celu i pozycji oraz limit kroków epizodu. Ślady tych prób są widoczne w nazwach zapisanych modeli i w plikach ewaluacji. Część wariantów, na przykład nagroda modulo, pozostała w historii eksperymentów. Strefę pól wokół depotu wyjściowego oznaczono w kanale przeszkód jako niedostępną dla robota, który nie opuszcza magazynu.

**Trzecia trudność** dotyczyła przejścia z treningu do magazynu. Środowisko treningowe operuje punktami do odwiedzenia i pomija stosy pojemników. System magazynowy wymagał rezerwacji miejsc i pojemników, przekładania pojemników blokujących, czasów zależnych od poziomu półki oraz anulowania zadań w trakcie ruchu. Położenie poszukiwanego pojemnika jest sprawdzane ponownie po każdej zakończonej interakcji. Gdy pojemnik danego typu jest w danej chwili przewożony przez innego robota, robot oczekuje i ponawia wyszukiwanie. Depot wyjściowy jest wybierany według sumy odległości Manhattan i liczby robotów już zmierzających do tego wyjścia. Reguły strefy wyjścia, wykrywania zablokowania i kolejności akcji przeniesiono z treningu, aby model otrzymywał w magazynie sytuację zbliżoną do tej, na której się uczył.

**Czwarta trudność** dotyczyła współbieżności. Symulacja, API i interfejs korzystają z jednego obiektu `SimulationManager`. Wspólna blokada obejmuje metody publiczne menedżera symulacji, dzięki czemu odczyt stanu odbywa się poza połową ticka. Trening i ewaluacja działają w osobnych wątkach i procesach, aby obsługa stron pozostawała dostępna. Przed startem treningu GAT aplikacja szacuje zapotrzebowanie na pamięć RAM dla bufora całego grafu oraz na pamięć VRAM dla batcha. Zbyt duża konfiguracja jest odrzucana z komunikatem wskazującym, który parametr należy zmniejszyć.

**Piąta trudność** dotyczyła architektury grafowej. Sieć GAT wymaga wspólnego grafu wszystkich agentów, maski miejsc nieaktywnych i cech krawędzi zgodnych zarówno w chwili wyboru akcji, jak i w chwili zapisu przejścia. Bufor doświadczeń przechowuje widoki, cechy, pozycje i cele wszystkich agentów, więc jego rozmiar rośnie z liczbą robotów szybciej niż bufor sieci MLP i CNN. Błędy budowy grafu poprawiano 23 grudnia 2026 r. 25 grudnia dopasowano enkoder do projektu: CNN dla widoku centralnego, wektor cech dla sąsiada oraz położenie celu sąsiada w cechach krawędzi. Po tej zmianie wytrenowano modele o nazwach katalogów zawierających enkoder splotowy, na przykład `GAT_k3c16p1_C256_N256_H4x64_O128`. Integracja gotowego modelu grafowego ze sterowaniem magazynowym pozostaje otwarta, ponieważ `DecisionManager` odtwarza architektury MLP i CNN, a katalogi zapisanych modeli grafowych mają nazwy zaczynające się od `GAT_`.

Z tych prac wynikły następujące korekty względem projektu:

1. **Komunikacja z interfejsem.** W koncepcji z podrozdziałów 2.2 i 2.3 przewidziano połączenie WebSocket do bieżącego przesyłania stanu symulacji. Specyfikacja z podrozdziału 3.3.2 i implementacja odświeżają ten stan callbackiem okresowym biblioteki Dash z komponentem `dcc.Interval`.
2. **Trwałość danych.** W opisie komponentu środowiska z podrozdziału 2.3 założono cykliczny zapis całego stanu systemu, łącznie z postępem zadań. Implementacja zapisuje mapę i zawartość stosów po każdej zmianie pojemników. Kolejka zleceń, zadania w toku i położenia robotów pozostają w pamięci procesu. Po ponownym uruchomieniu odtwarzana jest zawartość magazynu, a niezakończone zlecenia trzeba dodać ponownie.
3. **Odpowiedzialność TaskManager.** Opis diagramu klas z podrozdziału 3.2.2 przypisuje menedżerowi zadań wyznaczanie kolejnych punktów magazynu. W implementacji `TaskManager` kolejkuje zadania i przydziela je robotom, a `RobotManager` wyznacza kolejne cele i prowadzi robota.
4. **Odpowiedź API o stanie magazynu.** Endpoint `GET /api/warehouse` zwraca listę etykiet pojemników, zgodnie z przykładem z podrozdziału 3.3.1. Tabela 11 przewiduje listę pojemników wraz z opisami oraz liczbę dostępnych miejsc składowania. W widoku symulacji operator wyszukuje pojemnik po etykiecie i widzi jego ilość, a mapa pokazuje zapełnienie i pojemność pól składowania.
5. **Kolejność kanałów obserwacji.** Podrozdział 3.4.1 wymienia kanały lokalnego widoku w kolejności: przeszkody, własny cel, pozostali roboty oraz cele pozostałych robotów. W implementacji kanał 0 zawiera przeszkody, kanał 1 pozycje pozostałych robotów, kanał 2 ich cele, a kanał 3 własny cel. Liczba kanałów i rodzaj przekazywanej informacji pozostają zgodne z projektem. Ten sam układ obowiązuje w środowisku treningowym i w magazynie.
6. **Funkcja nagrody.** Wartości nagród zmieniono podczas treningu względem liczb podanych w podrozdziale 3.4.6. W projekcie kara za krok wynosi −0,01, nagroda za cel +1, kara za ruch niedozwolony −0,20, a kształtowanie nagrody zależy od zmiany odległości do celu. W zaimplementowanym środowisku obowiązują: `WAIT` −1, `GOOD_DIRECTION` +1,5, `BAD_DIRECTION` −6, `COLLISION` −20 oraz `GOAL` +100. Skala została dobrana, gdy mniejsze wartości dawały zbyt słaby sygnał przy długich epizodach i dużej liczbie robotów.
7. **Architektura GAT.** Przepływ agenta centralnego odpowiada projektowi z podrozdziału 3.4.2: lokalny widok przechodzi przez enkoder CNN, wynik jest łączony z wektorem cech dodatkowych, a sąsiad otrzymuje wektor cech bez lokalnego widoku. Względem projektu pozostają trzy różnice szczegółowe. Projekt umieszcza względne położenie sąsiada w wektorze cech sąsiada. W implementacji względne położenie sąsiada oraz położenie jego celu są zapisywane w cechach krawędzi i wpływają na siłę atencji, a `neighbor_mlp` dostaje wektor cech dodatkowych. Warstwa atencji korzysta z aktywacji LeakyReLU. Projekt wskazuje aktywację ELU oraz normalizację warstwową. Graf obejmuje wszystkich aktywnych agentów, także tych spoza lokalnego okna obserwacji, podczas gdy podrozdziały 2.5 i 3.4.2 opisują relacje z robotami w sąsiedztwie. Pierwsza wersja sieci dawała lokalny widok każdemu agentowi i opisywała krawędź samym położeniem sąsiada. 25 grudnia 2026 r. enkoder dopasowano do obecnej postaci.
8. **Użycie GAT w magazynie.** Podrozdział 2.3 przewiduje, że wytrenowane modele są udostępniane modułowi sterowania robotami. Trening architektury GAT z enkoderem CNN jest dostępny w module trenowania. Klasa `DecisionManager`, używana przez symulację magazynową, wczytuje modele MLP i CNN. Katalogi modeli grafowych mają nazwy zaczynające się od `GAT_`, a parser tej klasy odtwarza architektury MLP i CNN. Podłączenie modelu grafowego do sterowania w magazynie pozostaje otwarte.
9. **Metryka wydajności.** W podrozdziale 3.4.3 wydajność opisano jako stosunek najmniejszej możliwej liczby kroków do liczby kroków rzeczywistej, w przedziale od 0 do 100%. W pliku ewaluacji wydajność jest zapisana jako stosunek czasu rzeczywistego do czasu Manhattan. Na wykresie wartość jest mnożona przez 100 i pokazuje nadmiar drogi. Im niższa wartość, tym ruch jest bliższy trasie optymalnej.
10. **Współrzędne depotów treningowych.** W podrozdziale 3.4.7 depoty wejściowe mają współrzędne `(1, 1)` i `(1, 20)`, a wyjściowe `(20, 1)` i `(20, 20)`. Współrzędne obejmują wartość 20 na siatce 20 × 20, więc projekt stosuje indeksowanie od jedynki. W kodzie przyjęto indeksowanie od zera. Domyślne wejścia środowiska treningowego i mapa `warehouse_20x20.json` leżą w polach `(0, 0)` i `(19, 0)`, a wyjścia w polach `(0, 19)` i `(19, 19)`. Po przejściu na indeksowanie od zera wejścia z projektu leżałyby w polach `(0, 0)` i `(0, 19)`, a wyjścia w polach `(19, 0)` i `(19, 19)`. Implementacja umieszcza oba wejścia na krawędzi `y = 0` i oba wyjścia na krawędzi `y = 19`.
11. **Generator zleceń i podgląd zasobów.** Obie funkcje dodano ponad zakres projektu, aby ułatwić demonstrację symulacji i obserwację długiego treningu.
12. **Sterowanie ręczne.** Tabela 17 oraz opis widoku symulacji z podrozdziału 3.5 przewidują przełączenie robota w tryb ręczny i wskazanie pola docelowego. W implementacji operator może dodatkowo zażądać pobrania albo odłożenia pojemnika po dojściu robota do wskazanego pola. Ruch nadal wyznacza sieć neuronowa, a kontrola kolizji pozostaje aktywna.

Zapis i odczyt mapy odpowiadają tabelom 3 i 4: operator podaje nazwę przy zapisie i wybiera mapę z listy plików na serwerze. Wykres ewaluacji oraz wykres przebiegu treningu są wyświetlane w widoku Plots, zgodnie z tabelami 23 i 24. Widok zleceń umożliwia dodanie i anulowanie zlecenia, zgodnie z tabelami 12 i 16 oraz opisem z podrozdziału 3.5. Sterowanie symulacją obejmuje start, zatrzymanie, pauzę i wznowienie, zgodnie z tabelami 5–8. Solver TSP z podrozdziału 2.4 jest używany w środowisku treningowym, gdy kolejność pięciu punktów zadania nie jest narzucona. W magazynie zadanie dotyczy jednego pojemnika i jednego bieżącego celu, więc kolejność wynika z charakteru zadania.

Korekty zachowują cel systemu opisany w podrozdziale 2.1. Magazyn pozostaje siatką, zlecenia są dzielone na zadania, robot przewozi jeden pojemnik, ruch jest wybierany przez model uczenia ze wzmocnieniem, a kolizja jest zatrzymywana przed wykonaniem ruchu. Zmiany dotyczą zakresu trwałości, szczegółów interfejsu i API, wartości liczbowych wypracowanych w eksperymentach oraz szczegółów architektury grafowej i jej podłączenia do sterowania magazynowego.

## 4.14 Wartość dodana

Samodzielnie opracowano:

- format JSON mapy magazynu oraz zapis i odczyt stosów pojemników,
- klasy pól, pojemników, robota, zadania i zlecenia,
- reguły rezerwacji miejsc i pojemników,
- przebieg zadań składowania i pobierania, w tym przekładanie pojemników blokujących,
- trzy strategie wyboru pola odłożenia,
- budowę obserwacji robota w magazynie, zgodną z obserwacją treningową,
- kontrolę kolizji, strefę depotu wyjściowego i wykrywanie zablokowania,
- plik konfiguracji symulacji i sposób kodowania hiperparametrów w nazwie modelu,
- środowisko treningowe, funkcję nagrody, bufory doświadczeń i pętlę DQN,
- architektury MLP, CNN i GAT, w tym enkoder CNN agenta centralnego, cechy krawędzi z celem sąsiada i maskowanie nieaktywnych agentów,
- format plików ewaluacji i sposób liczenia metryk,
- endpointy REST API i walidację treści zlecenia,
- aplikację operatora z widokami przewidzianymi w projekcie,
- zestaw testów automatycznych.

Z bibliotek zewnętrznych wykorzystano elementy gotowe: PyTorch do sieci i uczenia, Gymnasium do interfejsu środowiska, Dash do interfejsu operatora, Flask do tras API, NumPy do obserwacji, Matplotlib do wykresów, PyVRP do opcjonalnego solvera TSP, Pygame do podglądu środowiska treningowego oraz pytest do testów. Algorytmy magazynowe, formaty danych, reguły ruchu, obserwacja, nagroda, sposób zapisu wyników i interfejs operatora zostały zdefiniowane w kodzie systemu.

System jest oprogramowaniem. W ramach pracy nie powstawał układ fizyczny, więc dokumentacja nie obejmuje zdjęć sprzętu. Materiałem ilustracyjnym są zrzuty ekranu wskazane w tekście oraz listingi i pliki danych.

## 4.15 Stan prac na koniec raportowanego okresu

Na dzień 25 grudnia 2026 r. działają: reprezentacja magazynu, zapis mapy, obsługa zleceń, sterowanie robotami modelami MLP i CNN, kontrola kolizji, symulacja z zatrzymaniem i wyprowadzeniem robotów, interfejs REST API, widoki operatora, trening modeli, w tym GAT z enkoderem CNN, ewaluacja i wykresy. Testy automatyczne przechodzą.

Do dokończenia pozostają przede wszystkim: podłączenie architektury GAT do modułu sterowania w symulacji magazynowej, wytrenowanie modeli grafowych w obecnej postaci enkodera oraz ich porównanie z modelami MLP i CNN na tych samych metrykach. Porównanie to jest potrzebne, aby ocenić założenie z podrozdziału 2.5, zgodnie z którym grafowa reprezentacja relacji między robotami ma poprawić koordynację ruchu.

## 4.16 Podsumowanie

Implementację prowadzono zgodnie z podziałem na komponenty przyjętym w projekcie. Najpierw zbudowano i wielokrotnie trenowano środowisko decyzyjne, potem system magazynowy, obsługę zleceń, API i interfejs operatora. W trakcie prac wprowadzono korekty dotyczące trwałości danych, podziału odpowiedzialności między klasami, odpowiedzi API o stanie magazynu, funkcji nagrody i sieci grafowej. Pierwsza wersja GAT dawała widok każdemu agentowi. Obecna wersja koduje widok agenta centralnego enkoderem CNN, a relację z sąsiadem opisuje cechami krawędzi, w tym położeniem celu sąsiada. Zaimplementowany system realizuje założony przebieg pracy magazynu: przyjmuje zlecenie, dzieli je na zadania, wprowadza roboty, prowadzi je do pól składowania z kontrolą kolizji i zapisuje zmianę zawartości stosów. Dalsze prace powinny zamknąć integrację modelu grafowego ze sterowaniem robotami w magazynie i uzupełnić porównanie architektur.
