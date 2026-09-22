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

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run video_app.py
```

Aplikacija se otvara u pregledniku na `http://localhost:8501`.

## 3. Gdje staviti snimku

- Upload kroz sučelje: ograničeno na **200 MB** po datoteci.
- Za veće snimke: stavi MP4 u `data/videos/` i u sučelju odaberi opciju
  "Lokalna putanja" te upiši punu putanju do datoteke (npr.
  `C:\Repozitorij\football-vision\data\videos\moja_snimka.mp4`).
- `data/videos/` i `data/video_runs/` **nisu u Gitu** (vidi `.gitignore`) —
  snimke i rezultati ostaju lokalni.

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
  Vidi 9b.
- `metadata.json` — verzija sheme, izvorni video, rezolucija, FPS/timebase
  način, interval obrade, model, verzije ovisnosti, tracker postavke,
  uređaj, broj obrađenih kadrova, status i putanje izlaznih datoteka.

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
pytest -q
```

Testovi (`tests/test_video_analysis_*.py`) pokrivaju, bez preuzimanja
modela ili mreže:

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
- Svih 11 automatiziranih testova prolazi (`pytest -q`).

**NIJE testirano (potrebna je stvarna nogometna snimka):**

- Stvarna detekcija i kvaliteta praćenja igrača — stabilnost track ID-ova
  kroz preklapanja, pokrivenost, položaj donje-središnje točke bounding
  boxa u odnosu na stopala — jer u ovoj sesiji nije bila dostupna nijedna
  stvarna snimka treninga/utakmice niti isječak iz SoccerTrack v2
  (zahtijeva prijavu na Hugging Face).
- Interakcija upload/preview/progress-bar kroz preglednik na stvarnom
  korisničkom kliku (ručno klikanje kroz UI) — provjerena je samo da
  se stranica ispravno servira i da backend logika radi ispravno kroz
  direktne pozive; puni "klik po klik" prolaz kroz sučelje s pravom
  snimkom ostaje na korisniku da isproba.
- Ponašanje na duljim/HD/60 fps snimkama i stvarna brzina obrade na
  ovom računalu (CPU vrijeme po sekundi videa) — nije izmjereno jer
  nema referentne snimke; ne uspoređuj s brojkama iz drugih projekata
  dok se ne izmjeri lokalno.

**Sljedeći korak za korisnika:** stavi jedan kratki (30–60 s) MP4 u
`data/videos/`, pokreni `streamlit run video_app.py`, odaberi ga kroz
"Lokalna putanja" i pokreni obradu. Provjeri prema odjeljku 7 plana u
`Football_Vision_Claude_Code_Prompt.md` (stabilnost identiteta,
pokrivenost, položaj, vrijeme, ponovljena obrada, praktična korist).
