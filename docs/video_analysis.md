# Football Vision — Video analiza (prva verzija / MVP)

Modul za detekciju osoba i privremeno praćenje (ByteTrack) na kratkom
isječku iz nepomične kamere. Prati kretanje u **pikselima slike** — nema
metara, km/h ni karte na nacrtu terena (to dolazi u drugoj fazi, nakon
kalibracije terena).

## 1. Instalacija

### Windows PowerShell (primarno okruženje)

```powershell
cd C:\Repozitorij\football-vision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ako PowerShell odbije pokrenuti `Activate.ps1` uz grešku o execution policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Linux / macOS (alternativa)

```bash
cd football-vision
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Na headless Linux serverima (bez X displaya, npr. Docker) zamijeni
`opencv-python` u `requirements.txt` s `opencv-python-headless` — izbjegava
ovisnost o sistemskim GUI bibliotekama (`libGL` i sl.).

Potvrđena verzija Pythona u razvoju: **3.13.7** (Windows). Ultralytics
službeno podržava Python 3.8+; ako koristiš stariju/drugu verziju, ponovno
provjeri kompatibilnost `torch`/`ultralytics` wheel-ova za tu verziju.

## 2. Pokretanje

Pokreći **iz korijena repozitorija** — tako Streamlit sigurno učita
`.streamlit/config.toml` (limit uploada 1024 MB). Streamlit 1.64 tu
datoteku čita i iz mape u kojoj je `video_app.py`, ali starije verzije
čitaju samo `$CWD/.streamlit/config.toml`, pa je korijen projekta
najsigurniji izbor:

```powershell
cd C:\Repozitorij\football-vision
.\.venv\Scripts\Activate.ps1
streamlit run video_app.py
# bez aktivacije: .\.venv\Scripts\python.exe -m streamlit run video_app.py
```

Aplikacija se otvara u pregledniku na `http://localhost:8501`. Nakon
promjene `.streamlit/config.toml` ili `MAX_UPLOAD_MB` zaustavi server
(Ctrl+C) i pokreni ga ponovno — Streamlit konfiguraciju čita samo pri
pokretanju.

## 3. Gdje staviti snimku

- **Preporučeno: "Lokalna putanja"** (zadana opcija) za snimku koja je već
  na ovom računalu — nema kopiranja kroz preglednik. Prihvaća razmake i
  okolne navodnike (Windows "Copy as path"), npr.
  `"C:\Repozitorij\football-vision\data\videos\moja snimka.mp4"`, ili
  relativnu putanju od korijena projekta (`data/videos/moja_snimka.mp4`).
- **Upload kroz sučelje:** do **1024 MB** po datoteci. Isti broj stoji na
  tri mjesta: `MAX_UPLOAD_MB` u `src/video_analysis/config.py`,
  `st.file_uploader(..., max_upload_size=MAX_UPLOAD_MB)` u `video_app.py`
  i `[server] maxUploadSize = 1024` u `.streamlit/config.toml` (test
  `tests/test_app_state.py` provjerava da se slažu). Upload se sprema u
  `data/videos/uploads/<ime>_<sha256-prefiks>.mp4`: dvije različite
  datoteke istog imena više se ne prepisuju, a ista datoteka se ne
  zapisuje ponovno pri svakom osvježavanju stranice.
- Rezultati obrade vezani su uz točnu snimku (putanja + veličina + vrijeme
  izmjene). Kad odabereš drugu snimku, stari rezultati se **ne prikazuju**
  dok ne pokreneš novu obradu.
- `data/videos/`, `data/video_runs/` i `data/application/` **nisu u Gitu**
  (vidi `.gitignore`) — snimke, rezultati i privatni materijali ostaju lokalni.

Preporučeno za prvu provjeru: **30–180 sekundi**, povišena nepomična
kamera, bez zumiranja tijekom isječka, teren vidljiv u kadru. Izvor za
testne isječke: [SoccerTrack v2 na Hugging Faceu](https://huggingface.co/datasets/atomscott/soccertrack-v2)
(zahtijeva prijavu i prihvaćanje uvjeta korištenja) ili vlastita snimka
treninga.

## 4. Model, tracker i licenca

- Detekcija: `yolo11n.pt` — službeni Ultralytics pretrained model (COCO,
  klasa "person"). Preuzima se automatski pri prvom pokretanju u
  `data/models/yolo11n.pt` (~5 MB, treba mrežni pristup). Ako preuzimanje
  ne uspije, aplikacija to jasno prijavi u statusu obrade ("model se nije
  mogao preuzeti niti učitati") — ne prikazuje demonstracijske rezultate
  umjesto stvarne detekcije.
  - Alternativa bez interneta: ručno preuzmi `yolo11n.pt` na drugom
    računalu i stavi ga u `data/models/yolo11n.pt` prije pokretanja.
  - Licenca modela i koda: Ultralytics YOLO je pod **AGPL-3.0** (ili
    komercijalnom Ultralytics licencom). Prije bilo kakve komercijalne
    distribucije ovog alata provjeri uvjete na
    [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) i
    [docs.ultralytics.com/models/yolo11](https://docs.ultralytics.com/models/yolo11/).
  - `yolo11n.pt` je istreniran na COCO datasetu (osobe općenito, ne
    specifično nogometaši) — očekuj lošiju detekciju malih/udaljenih
    igrača i moguće miješanje sudaca/trenera s igračima.
- Praćenje: **ByteTrack**, eksplicitno postavljen (`bytetrack.yaml`), ne
  oslanja se na promjenjivi zadani tracker biblioteke. Koristi paket `lap`
  za linear assignment (uključen u `requirements.txt`).
- Dataset SoccerTrack v2 ima vlastite uvjete pristupa (prijava na Hugging
  Face) — provjeri ih prije korištenja snimki iz njega izvan osobnog testa.

## 4a. FFmpeg (pregled videa u pregledniku)

OpenCV `VideoWriter` zapisuje `annotated.mp4` kodekom `mp4v` (MPEG-4
Part 2) jer taj kodek radi bez dodatnih sistemskih paketa. Vecina
preglednika (Chrome, Edge, Firefox) taj kodek **ne zna dekodirati** u
HTML5 `<video>` elementu, pa nakon obrade pipeline pravi zasebnu H.264
kopiju `annotated_web.mp4` (vidi odjeljak 7) preko FFmpeg-a. Za to treba
jedno od sljedeceg:

- **Preporuceno, bez sistemske instalacije:** paket `imageio-ffmpeg` je
  vec u `requirements.txt` — `pip install -r requirements.txt` ga
  instalira u `.venv` zajedno sa staticki povezanim ffmpeg programom
  (~30 MB), pa nema dodatnog koraka na Windows/Linux/macOS.
- **Alternativa, sistemski FFmpeg:** ako je `ffmpeg` vec u sistemskom
  PATH-u (`ffmpeg -version` u terminalu), koristi se automatski i ima
  prednost pred paketom `imageio-ffmpeg`. Instalacija na Windowsu:
  `winget install --id Gyan.FFmpeg`, zatim novi terminal.

Ako ni jedno ni drugo nije dostupno, obrada (video/CSV/JSON) i dalje
uspije, ali `annotated_web.mp4` se ne stvara i sucelje to jasno prikaze
kao upozorenje — `annotated.mp4` ostaje preuzimiv i reproducira se
lokalnim playerom (VLC).

## 5. CPU / GPU

Prva verzija radi na CPU-u bez ikakvih dodatnih koraka. GPU je opcionalan:

1. Provjeri imaš li NVIDIA GPU i odgovarajući CUDA driver.
2. Instaliraj CUDA build PyTorcha **prije** ostatka `requirements.txt`,
   prema uputama na [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)
   (odaberi svoju CUDA verziju).
3. Trenutna verzija sučelja uvijek postavlja `device="cpu"` — GPU podrška
   je pripremljena u `ProcessingConfig.device`, ali UI prekidač za GPU nije
   dio ove faze (izbjegavamo tvrditi ubrzanje koje nismo izmjerili na
   stvarnom računalu). Za ručno testiranje na GPU-u promijeni
   `device="cpu"` u `device="0"` u `video_app.py` (funkcija `_detect_device`)
   i izmjeri stvarno ubrzanje na svom hardveru.

## 6. Tijek rada u sučelju

1. **Učitaj snimku** — upload ili lokalna putanja.
2. **Pregled** — rezolucija, FPS, procijenjeno trajanje, prvi kadar.
3. **Isječak i postavke** — početak i trajanje (zadano 60 s, najviše 180 s),
   opcionalni ROI (ograničenje područja analize), prag pouzdanosti.
4. **Pokreni obradu** — kadar po kadar, s prikazom napretka. Video se ne
   učitava cijeli u RAM.
5. **Rezultati** — status obrade, preuzimanje označenog videa (MP4), CSV-a
   i JSON metapodataka, popis privremenih track ID-ova (s prvim/zadnjim
   opažanjem i brojem kadrova — **to nije broj stvarnih igrača**) i graf
   putanje odabranog ID-a u koordinatama slike (x udesno, y prema dolje).
   Graf koristi isti filtrirani pogled kao tablica (bez ROI/ručno
   isključenih redaka) i **prekida liniju** gdje ID nije opažen, umjesto da
   spoji dvije odvojene dionice ravnom crtom.

Ponovno iscrtavanje stranice (npr. promjena odabranog track ID-a) **ne**
pokreće novu obradu — rezultat ostaje u `st.session_state` dok korisnik
ponovno ne klikne "Pokreni obradu".

## 7. Izlazne datoteke

Svaka obrada dobiva jedinstveni `run_id` i zasebnu mapu
`data/video_runs/<run_id>/`:

- `annotated.mp4` — izvorna rezolucija i trajanje isječka, okviri + ID-ovi
  + kratki trag kretanja (boja stabilna po track ID-u unutar obrade).
  Kodek: `mp4v` (MPEG-4 Part 2), radi bez dodatnih sistemskih codec paketa
  na Windows/Linux/macOS, ali većina preglednika ga ne zna dekodirati u
  HTML5 `<video>` — koristi gumb za preuzimanje i otvori ga lokalnim
  playerom (VLC i sl.) ako ga trebaš izvan aplikacije.
- `annotated_web.mp4` — zasebna H.264/`yuv420p`/`+faststart` kopija istog
  označenog videa, napravljena FFmpeg pretvorbom nakon obrade
  (`video_analysis.video_io.transcode_to_browser_mp4`). Ovu datoteku
  Streamlit sučelje prikazuje u pregledniku (`st.video()`); `annotated.mp4`
  ostaje netaknut i i dalje je dostupan za preuzimanje. Pretvorba treba
  FFmpeg — vidi odjeljak 4. Ako FFmpeg nije dostupan ili pretvorba ne
  uspije, ova datoteka se ne stvara, sučelje to jasno prijavljuje kao
  upozorenje, a obrada (video/CSV/JSON) se svejedno računa kao uspješna
  ako su detekcije zapisane.
- `tracks.csv` — stupci: `run_id, segment_id, frame_index, timestamp_s,
  track_id, class_name, confidence, x1, y1, x2, y2, foot_x_px, foot_y_px,
  observed, roi_excluded`. Koordinate su u **izvornoj dekodiranoj
  rezoluciji** videa. `frame_index`/`timestamp_s` odnose se na izvorni
  video (ne na isječak). `observed=True` za svaki redak — prva verzija ne
  interpolira niti predviđa pozicije. `roi_excluded=True` znači da je tocka
  stopala te detekcije bila izvan postavljenog poligonalnog ROI-ja (vidi
  9a) — **redak ostaje u CSV-u** radi provjerljivosti, samo je izostavljen
  iz zadanog prikaza (tablica/graf/video).
- `corrections.csv` (ako postoji) — ručne korekcije po track ID-u (npr.
  "ovo je sudac"), zaseban zapis koji **ne mijenja** `tracks.csv`. Stupci:
  `run_id, segment_id, track_id, label, start_s, end_s, created_at, note`.
  Vidi 9b. Korekcija vrijedi samo za retke istog `run_id` + `segment_id`
  (isti broj ID-a u drugoj obradi je druga osoba).
- `frames.csv` — jedan redak po obrađenom kadru, i kad nema detekcija
  (`frame_index, timestamp_s, n_detections, n_with_track_id`). Služi za
  provjeru da dvije obrade koje uspoređujemo imaju iste dekodirane kadrove.
- `metadata.json` — verzija sheme (1.3), izvorni video, rezolucija,
  FPS/timebase način, interval obrade, model, verzije ovisnosti, tracker
  postavke, **efektivni YAML trackera** (`tracker_settings`), **što je
  tracker stvarno radio** (`tracker_diagnostics`: broj koraka, jesu li
  tragovi nosili ReID značajke), vrijeme obrade (`timing`), uređaj, broj
  obrađenih kadrova, status i putanje izlaznih datoteka.

`track_id` vrijedi **samo unutar** svog `run_id`/`segment_id` — nije
globalni identifikator igrača i ne jamči isti identitet nakon prekida
praćenja (npr. preklapanja igrača).

## 9a. Ulazna rezolucija (imgsz) — zasto je vazna za sirok kadar

YOLO zadano smanjuje ulazni kadar na `640` piksela prije detekcije ako se
`imgsz` ne postavi eksplicitno. Za širokokutne/panoramske snimke (npr.
3840px širine, spojeni dual-fisheye kadar cijelog terena) to udaljene
igrače svede na svega nekoliko piksela, pa ih detektor jednostavno ne
prijavljuje — cak i kad su vizualno jasno vidljivi. Ovo je bio **primarni
uzrok** rupa u praćenju na stvarnoj testnoj snimci (izmjereno direktnom
usporedbom `model.predict()` na istim kadrovima, vidi
`src/video_analysis/diagnostics.py`):

| t (s) | imgsz 640 | imgsz 1280 |
|---|---|---|
| 15 | 0 detekcija | 6 detekcija |
| 25 | 0 detekcija | 9 detekcija |
| 35 | 0 detekcija | 4 detekcije |

Zadana vrijednost je sada `imgsz=1280` (`ProcessingConfig.imgsz`,
podesivo u sučelju). Cijena: obrada je oko 20-25% sporija po kadru
(izmjereno na stvarnoj snimci: ~74ms → ~91ms po kadru na CPU-u), sto je
zanemarivo naspram gubitka vecine detekcija.

## 9b. Ručno isključivanje traga (npr. sudac)

Detektor klase "person" ne razlikuje igrača od suca/trenera/osobe uz teren
— to zahtijeva ručnu odluku ili poligonalni ROI (9c). U sučelju, nakon
obrade: odaberi `track_id`, označi ga kao "Sudac" ili "Isključeno", spremi.
Korekcija se veže uz `run_id + track_id` (opcionalno vremenski raspon), **ne
globalno uz sam broj ID-a** — ID-ovi se ne prenose između obrada. Tablica i
graf odmah koriste filtrirani prikaz; gumb "Ponovno iscrtaj video s
korekcijama" generira **zasebnu** `annotated_corrected.mp4` iz već
spremljenih detekcija u `tracks.csv` (bez ponovnog pokretanja
YOLO/ByteTracka) — izvorni `annotated.mp4` ostaje nepromijenjen.

## 9c. Poligonalni ROI (granica terena)

Uz postojeći pravokutni ROI (crop prije detekcije), sučelje nudi i
jednostavan poligonalni ROI: unos vrhova poligona (x,y po retku) koji prati
vidljivu granicu terena, s podesivom tolerancijom u pikselima (da igrači na
aut-liniji/golmani na golovoj liniji ne budu pogrešno izbačeni). Filtrira
se PO DETEKCIJI (točka stopala), NAKON detekcije — izbačene detekcije
ostaju u `tracks.csv` s `roi_excluded=True` radi provjerljivosti.

Ograničenja: poligon ne razlikuje glavnog suca UNUTAR terena od igrača —
isključuje samo osobe izvan poligona (npr. pomoćnog suca na liniji).
Poligon vrijedi samo za isječak/obradu za koju je definiran; ništa se
automatski ne prenosi u sljedeću obradu. Ako se kamera unutar isječka
pomakne ili zumira, fiksni poligon više ne odgovara stvarnoj granici
terena — potrebno je ponovno označavanje, ne postoji automatska detekcija
promjene kadra.

## 9d. Preostala neizvjesnost: stabilnost ID-ova

Popravak `imgsz` rješava nestanak detekcija (glavni prijavljeni problem),
ali track ID-ovi na ovoj snimci (noćna, širokokutna, dosta mali igrači)
ostaju dijelom nestabilni — dulji ID-ovi lomе se nakon nekoliko sekundi.
Dijagnosticirano: naš `confidence_threshold` (zadano 0.25) prosljeđuje se
kao `conf` u `model.track()`, sto YOLO primjenjuje PRIJE nego detekcije
uopce stignu do ByteTracka — time je ByteTrackov `track_low_thresh: 0.1`
(drugostupanjsko povezivanje za slabije detekcije) trenutno neaktivan, jer
nista ispod 0.25 nikad ne stigne do trackera. Probni test s nizim conf
(0.1) na istom uzorku pokazao je blago poboljsanje (najduzi trag 191→222
kadrova, broj ID-ova <3 kadra 21→15), ali ne potpuno rjesenje, i nije
vizualno provjeren rizik laznih detekcija pri nizem pragu — **nije
promijenjen zadani prag** dok se to ne provjeri. Ovo ostaje otvoreno za
sljedeci korak, ne za automatsko rjesenje povecanjem `track_buffer`.
(Napomena o porijeklu: brojke 191→222 i 21→15 potječu iz ranije ručne
probe na neodređenom uzorku iste snimke, prije postojanja
`compare_tracking.py`; nisu ponovljene istom metodom.)

## 9e. Eksperiment kontinuiteta ID-a (`compare_tracking.py`)

Kontrolirana usporedba nastavlja 9d: isti dekodirani kadrovi, isti model,
`imgsz`, uređaj i ROI; mijenja se samo tracker i prag detektora (A–D).
Opis, rezultati i ograničenja (engleski): [experiment.md](experiment.md).
Zadani prag u aplikaciji **ostaje 0.25** dok ručni pregled događaja ne
pokaže da niži prag ne prebacuje ID-ove na krive igrače.

```powershell
python compare_tracking.py --demo        # sintetički test, bez težina i videa
python compare_tracking.py --scan --video "data/videos/match.mp4" --seconds 25
python compare_tracking.py --video "data/videos/match.mp4" --start 97 --seconds 25 --suite portfolio --export-demo B
python compare_tracking.py --summarize-review "data/video_runs/comparisons/<mapa>/review/review_sheet.csv"
```

Izlazi sa stvarne snimke idu u `data/video_runs/comparisons/` i
`data/application/` — oboje je izvan Gita. Upute za ručni pregled
događaja: [experiment.md](experiment.md#manual-review).

## 8. Ograničenja prve verzije

- Samo jedan neprekinuti isječak iz nepomične kamere po obradi (bez
  automatskog rješavanja TV rezova, zumiranja ili panorama-stitchinga).
- Detektor prijavljuje sve osobe u kadru (sudac, treneri, osobe uz teren),
  ne samo igrače — koristi pravokutni ili poligonalni ROI (9c), ili ručno
  isključi trag nakon obrade (9b), da ograničiš rezultat.
- Nema kalibracije terena, metara, km/h ni heatmapa (druga faza).
- `confidence` je pouzdanost pojedine detekcije, **ne** procjena točnosti
  cijele putanje — aplikacija ne prikazuje izmišljeni ukupni postotak
  točnosti niti ukupnu prijeđenu udaljenost.
- Vremenske oznake dolaze izravno od dekodera (`CAP_PROP_POS_MSEC`) po
  kadru, što pokriva i CFR i VFR izvore bez prešutne pretpostavke o
  konstantnom FPS-u; način je zabilježen u `metadata.json` kao
  `timebase_mode`.

## 9. Rješavanje čestih grešaka

| Greška / simptom | Uzrok | Rješenje |
| --- | --- | --- |
| "Video se ne može otvoriti" | Nepodržan kodek/kontejner ili oštećena datoteka | Provjeri da je MP4 s H.264 videom; pokušaj ponovno eksportirati/konvertirati (npr. FFmpeg) |
| "Model se nije mogao preuzeti niti učitati" | Nema mrežnog pristupa za prvo preuzimanje `yolo11n.pt` | Preuzmi `yolo11n.pt` ručno i stavi ga u `data/models/yolo11n.pt` |
| `Activate.ps1` ne radi u PowerShellu | Execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` pa ponovi |
| Sporo na CPU-u | `yolo11n` na CPU-u obrađuje sporije od stvarnog vremena, pogotovo na dužim/HD isječcima | Očekivano za prvu verziju; koristi kraće/manje isječke za brzu provjeru ili instaliraj GPU build torcha |
| Pregled videa u pregledniku prazan/ne radi, ali preuzimanje radi | FFmpeg nedostupan (ni sistemski ni `imageio-ffmpeg`) pa `annotated_web.mp4` nije napravljen — `annotated.mp4` (mp4v) sam po sebi ne radi u HTML5 playeru | `pip install -r requirements.txt` (dodaje `imageio-ffmpeg`) pa ponovno pokreni obradu; ili preuzmi `annotated.mp4` i otvori lokalnim playerom (VLC) |
| "Nijedna osoba nije detektirana" | Kamera prevelika/premala, loš kut, prekratak/pogrešan isječak, ili test-snimka bez ljudi | Provjeri isječak sadrži vidljive osobe primjerene veličine; probaj bez ROI-ja |

## 10. Testovi

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

Testovi (`tests/`) pokrivaju, bez preuzimanja modela, mreže ili privatne
snimke:

- `test_compare_tracking.py`: odabir trackera i efektivni YAML (run D se od
  C razlikuje samo u `with_reid`), svježe stanje po runu, odvojene mape,
  odbacivanje nepotpunih/neporavnatih runova i lažnog "ReID", prazne
  detekcije, rupe, brojanje u sažetku, sintetički ByteTrack test i CLI
  (uključujući putanje greške);
- `test_review_and_events.py`: odabir događaja iz geometrije detekcija,
  review redovi koji ostaju `pending`, sažetak pregleda s nepoznatim i
  nesigurnim ishodima, provjeren usporedni video;
- `test_app_state.py`: navodnici/razmaci u putanji, upload istog imena ne
  prepisuje drugi, rezultati vezani uz točnu snimku, isti limit uploada na
  tri mjesta, korekcije ne "cure" među runovima, graf prekida liniju na rupama;

- transformaciju koordinata natrag u izvornu rezoluciju nakon ROI/crop-a;
- čitanje pravih video metapodataka i vremenskih oznaka/početnog offseta
  isječka na sintetički generiranom testnom videu;
- ponašanje pipelinea kad nema detekcija (bez pada aplikacije);
- da se stanje trackera **ne** prenosi iz jedne obrade u drugu (svaki
  `process_video()` poziv koristi svježe učitan tracker);
- valjanost odabranog isječka (npr. početak izvan trajanja videa).
- FFmpeg pretvorbu `annotated.mp4` (mp4v) u `annotated_web.mp4` (H.264):
  uspješnu pretvorbu s provjerom da se izlaz stvarno dekodira (ne samo da
  datoteka postoji), jasnu grešku kad FFmpeg nije dostupan (bez tihog
  lažnog uspjeha), te da pipeline u tom slučaju obradu ipak prijavi kao
  uspješnu uz vidljivo upozorenje umjesto da sakrije problem prikaza.

Stvarno YOLO/ByteTrack ponašanje testira se ručno na stvarnoj snimci (vidi
odjeljak 11), ne automatiziranim unit testovima.

## 11. Što JE i NIJE stvarno testirano

**Stvarno provjereno u ovoj implementaciji:**

- Cijeli tehnički put — učitavanje YOLO modela (uz automatsko preuzimanje
  `yolo11n.pt` s Ultralytics servera), ByteTrack inicijalizacija, obrada
  kadar-po-kadar, pisanje `annotated.mp4`/`tracks.csv`/`metadata.json`,
  ispravno trajanje i FPS izlaznog videa — proveden je end-to-end smoke
  test na kratkom sintetički generiranom videu (bez stvarnih osoba u
  kadru), pokretanjem `pipeline.process_video()` izravno.
- Streamlit sučelje se pokreće bez grešaka pri importu/renderiranju
  početne stranice (provjereno pokretanjem `streamlit run video_app.py` i
  HTTP zahtjevom na lokalni port).

**Dodatno provjereno u prosincu 2026. (stvarna snimka 3840×1906, 25 fps, 240 s):**

- `streamlit.testing.v1.AppTest` (bez preglednika): otvaranje stvarne
  snimke preko "Lokalna putanja" s navodnicima i razmacima → rezolucija,
  FPS, trajanje i pregled prvog kadra prikazani; obrada kratkog
  sintetičkog isječka → rezultati prikazani; zamjena snimke → stari
  rezultati sakriveni; povratak na prvu snimku → rezultati opet vidljivi;
  nepostojeća putanja → jasna greška.
- Pokrenut Streamlit server iz korijena projekta: stvarni HTTP PUT
  sintetičke datoteke od 250 MB na upload rutu prihvaćen (HTTP 204), a
  najavljenih 1100 MB odbijeno (HTTP 413). XSRF zaštita je za taj testni
  proces bila isključena jer testni klijent nema kolačić preglednika.
- Usporedba A–D na isječku 97–122 s: sve četiri obrade uspješne,
  poravnate i bit-identične pri ponovljenom izvođenju (vidi
  [experiment.md](experiment.md)).
- Automatizirani testovi prolaze (`python -m pytest -q`).

**Dodatna provjera prijenosa u pregledniku** (izvedena neovisno, u
zasebnom testnom okruženju; nije ponovljena na ovom računalu)

- Chromium bez grafičkog sučelja prihvatio je probni MP4 od 512 MiB
  preko polja za odabir datoteke uz uključenu XSRF zaštitu (HTTP 204).
  Pregled je prikazao prvi kadar i metapodatke. Datoteka je sadržavala
  kratak sintetički video s dodatnim praznim prostorom do zadane veličine.
  Ta provjera pokriva prijenos i pregled, a ne kvalitetu praćenja.

**I dalje NIJE testirano:**

- Je li ID nakon preklapanja ostao na **istom** igraču — ručno je
  pregledan tek jedan od 16 redaka (E3 / D: ID 116 prešao je s plavog na
  bijelog igrača, potvrđeno kadar po kadar u videu). Ostalih 15 redaka u
  `review/aligned/review_sheet.csv` čeka ručni pregled.
- Ponašanje na GPU-u i na snimkama s pomičnom kamerom/zumiranjem.

### Ručni pregled E1–E4

Ako koristiš postojeću usporedbu, ponovno izradi slike iz spremljenih
rezultata. U naredbi zamijeni ime mape i izvornu snimku.

```powershell
python compare_tracking.py --from-comparison "data/video_runs/comparisons/<mapa>" --video "data/videos/utakmica.mp4"
```

U ispisanoj mapi `review/aligned/` (ili `aligned_2/` i dalje) nalaze se
nove slike i prazna tablica za ocjenjivanje. Postojeće bilješke ostaju
u staroj mapi. Pregledaj pet trenutaka u svakom retku. Oznaka T je
na drugom kadru, točno na početku preklapanja. Prvi kadar daje kontekst.
Ako nije jasno koji je igrač izašao iz preklapanja, označi `uncertain`.
Za nepregledane retke ostavi `pending`. Za pregledane upiši `reviewed`
u `review_status` te ishod u `outcome` prema [uputama](experiment.md#manual-review).
Na kraju upotrijebi `--summarize-review` s putanjom do popunjene tablice.
