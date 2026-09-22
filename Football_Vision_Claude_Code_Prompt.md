# Football Vision — ideja, arhitektura i prompt za Claude Code

Pripremljeno: 22. rujna 2026.

Ovaj plan odnosi se na aplikaciju za računalni vid i analizu kretanja nogometaša iz videa, o kojoj smo razgovarali. Cilj je mali, upotrebljiv modul koji se kasnije može povezati s postojećim nogometnim analitičko-skautskim sustavom.

## 1. Ideja projekta

**Radni naziv:** Football Vision.

**Korisnik:** nogometni analitičar, trener ili skaut koji ima videosnimku treninga ili utakmice.

**Problem:** ručno pregledavanje snimke i praćenje kretanja jednog igrača oduzima vrijeme. Korisniku treba označeni video i pregled putanje koji može provjeriti i koristiti u analizi.

**Prva vrijednost:** učitaj kratak video, prati vidljive osobe, odaberi identifikator igrača i izvezi označeni video i koordinate putanje. Identifikatori su privremeni; aplikacija u početku ne zna ime igrača ni broj dresa.

**Kasnija vrijednost:** karta kretanja na nacrtu terena, procjena prijeđene udaljenosti tijekom valjanog praćenja, ručno povezivanje s profilom igrača i skautskim izvještajem.

Projekt najprije služi kao portfolio i alat za provjeru ideje s trenerom. Mogućnost naplate ovisi o točnosti, kvaliteti ulaznih snimki i korisnosti izvještaja.

## 2. Što točno napraviti prvo

Prvi MVP obrađuje lokalni, neprekinuti isječak od 30 do 180 sekundi. Preporučena je povišena nepomična kamera, bez zumiranja, s vidljivim terenom. Obrada može biti sporija od stvarnog vremena.

| Funkcija | Prvi MVP | Kasnije |
| --- | --- | --- |
| Učitavanje MP4 snimke i odabir vremenskog isječka | Da | Više formata po potrebi |
| Pregled trajanja, rezolucije i vremenske osnove | Da | Obrada velikih arhiva |
| Detekcija osoba i praćenje privremenih ID-ova | Da | Model prilagođen nogometu |
| Okviri, ID-ovi i kratki trag kretanja na videu | Da | Razlikovanje momčadi i uloga |
| Izvoz MP4, CSV i metapodataka obrade | Da | PDF izvještaj za klub |
| Odabir putanje i prikaz u koordinatama slike | Da | Karta na stvarnom terenu |
| Kalibracija terena | Ne | Druga faza |
| Metri, km/h i sprintovi | Ne | Tek nakon validacije kalibracije i putanja |
| Povezivanje s bazom skautskog sustava | Ne zahtijeva se | Treća faza |
| Automatsko prepoznavanje imena i broja dresa | Ne | Poseban napredni zadatak |
| Analiza svih 90 minuta televizijskog prijenosa | Ne | Zasebna kasnija faza |

Detektor osoba može označiti i suca, trenera ili osobu uz teren. U početku zato omogućiti ograničenje područja analize i ručni izbor putanja, a broj pronađenih ID-ova ne predstavljati kao broj stvarnih igrača.

## 3. Predložena arhitektura

Jedna lokalna Python aplikacija. Sučelje i obrada videa imaju odvojene odgovornosti. Postojeći skautski sustav ostaje glavni projekt ako već postoji u otvorenoj mapi.

| Sloj | Odgovornost | Početni izbor |
| --- | --- | --- |
| Sučelje | Učitavanje, postavke, napredak, pregled i preuzimanje | Streamlit ili postojeće sučelje projekta |
| Obrada videa | Čitanje kadrova, vremenske oznake, rezanje intervala, zapis videa | OpenCV; FFmpeg kada je potreban za format ili kodiranje |
| Detekcija i praćenje | Pronalazak osoba i povezivanje detekcija kroz vrijeme | Ultralytics YOLO i izričito odabran ByteTrack |
| Podaci i prikazi | Putanje, tablice i slike | NumPy, pandas, Matplotlib |
| Lokalno spremanje | Izolirana mapa svake obrade | Datoteke MP4, CSV i JSON |
| Kasnija integracija | Veza obrade i stvarnog profila igrača | Postojeći sloj baze, tek nakon pregleda projekta |

ByteTrack je početni izbor za jednostavan isječak iz nepomične kamere. BoT-SORT ostaje moguća zamjena za kasnije pokuse. Model i konfiguracija trackera moraju biti zapisani uz rezultate. Ne oslanjati se na trenutačni zadani tracker biblioteke.

**Predloženi moduli** — Claude ih treba prilagoditi stvarnoj strukturi repozitorija:

| Datoteka / mapa | Sadržaj |
| --- | --- |
| `video_app.py` ili postojeća stranica aplikacije | Tanka UI integracija |
| `src/video_analysis/config.py` | Provjerene postavke obrade |
| `src/video_analysis/video_io.py` | Otvaranje, metapodaci, čitanje i kodiranje |
| `src/video_analysis/tracking.py` | YOLO i stanje trackera za jednu obradu |
| `src/video_analysis/pipeline.py` | Redoslijed obrade i obavijesti o napretku |
| `src/video_analysis/visualization.py` | Okviri, ID-ovi, tragovi i prikaz putanje |
| `src/video_analysis/export.py` | CSV, JSON i putanje izlaznih datoteka |
| `tests/test_video_analysis_*.py` | Testovi stvarnih rizika obrade |
| `data/videos/` | Lokalne ulazne snimke, izvan Gita |
| `data/video_runs/<run_id>/` | Izlazi pojedine obrade, izvan Gita |
| `docs/video_analysis.md` | Pokretanje, ograničenja i rezultati provjere |

Za MVP nisu potrebni FastAPI, Redis, Celery, Docker, plaćeni AI API ni nova baza. Ako postojeći projekt već koristi dio tih alata, iskoristiti ih samo kada pojednostavljuju ovu funkciju. CPU je podržan; GPU je opcionalan i ubrzanje se mjeri na stvarnom računalu.

## 4. Snimka za početak

Prvi izvor: [SoccerTrack v2 na Hugging Faceu](https://huggingface.co/datasets/atomscott/soccertrack-v2). Dataset opisuje četverominutne isječke u `mot/` s oznakama za praćenje. Pristup zahtijeva prijavu i prihvaćanje uvjeta. Za prvo pokretanje dovoljan je jedan isječak; nije potrebno preuzimati cijeli skup.

Iz njega odabrati 30–60 sekundi za početnu provjeru. Može se koristiti i vlastita snimka treninga ili snimka koju klub ustupi za ovu namjenu.

**Važna razlika:** panoramska i fisheye snimka može biti dobra za test detekcije, ali se ne smije automatski smatrati slikom na koju je dovoljna jedna ravninska homografija. Za metre treba provjeriti projekciju i koristiti odgovarajuću korekciju ili kalibraciju. Dataset ima i kalibracijske podatke; njihovo korištenje pripada drugoj fazi.

## 5. Glavni prompt — kopiraj cijeli blok u Claude Code

```text
Radi kao iskusni Python developer za računalni vid. Izradi prvu funkcionalnu
verziju aplikacije Football Vision za analizu kretanja nogometaša iz lokalnog
videozapisa. Želim konkretan kod, pokretanje i provjeru, a ne samo prijedlog.
Komuniciraj sa mnom na hrvatskom i kratko objasni važne odluke.

KONTEKST
Radim na nogometnom analitičko-skautskom sustavu. Ovaj modul treba omogućiti
učitavanje kratke snimke, detekciju osoba, praćenje privremenih ID-ova, prikaz
putanja te izvoz označenog videa i CSV podataka. Cilj je korisna prva verzija
za učenje i portfolio, s mogućnošću kasnije integracije u skautski sustav.

A. PRVO PREGLEDAJ PROJEKT
- Pročitaj projektne upute, uključujući postojeći CLAUDE.md/AGENTS.md ako ih ima.
- Pregledaj strukturu, git status, način pokretanja i deklarirane ovisnosti.
- Utvrdi je li ovo postojeća aplikacija ili nova mapa. Nemoj pretpostaviti
  da postoje scout_app.py, Supabase ili neki drugi konkretni moduli.
- Ako postoji Streamlit aplikacija, uklopi stranicu Video analiza prema njenim
  konvencijama. Poslovna logika neka bude neovisna o sučelju.
- Ako je mapa prazna, napravi minimalnu samostalnu Streamlit aplikaciju.
- Ako postojeći framework nije Streamlit, poštuj ga; za prototip možeš dodati
  izoliranu Python aplikaciju i opisati buduće povezivanje.
- Sačuvaj korisničke izmjene, postojeću funkcionalnost, bazu i konfiguraciju.
- Ne ispisuj tajne iz .env ili drugih konfiguracijskih datoteka.
- Daj kratak plan, zatim odmah nastavi s implementacijom prve faze.

B. TEHNOLOGIJA I OPSEG
- Python u izoliranom virtualnom okruženju; zadrži postojeću podržanu verziju.
  Za novi projekt preferiraj Python 3.11 ako ga ovisnosti podržavaju.
- Ultralytics YOLO: mali službeni pretrained detection model s klasom person.
  Provjeri naziv dostupnog modela u službenoj dokumentaciji i zabilježi izbor.
  Ne izmišljaj nazive modela, API-je ni rezultate preciznosti.
- Tracker izričito postavi na ByteTrack, nemoj koristiti promjenjivi default.
- OpenCV za video; NumPy/pandas za koordinate; Matplotlib za statični prikaz.
- Koristi postojeći dependency manager. U novom projektu dovoljna je
  jednostavna deklaracija provjerenih ovisnosti i jasne upute za instalaciju.
- Omogući CPU i opcionalni dostupni GPU. Ne zahtijevaj CUDA-u za pokretanje UI-ja.
- Model se smije preuzeti iz službenog izvora; prikaži što se preuzima.
  Ako preuzimanje ili pristup mreži ne uspije, omogući lokalnu putanju težina
  i daj točnu poruku. Ne zamijeni stvarnu detekciju demonstracijskim rezultatima.
- Video ostaje lokalno. Nemoj ga slati na vanjske servise.
- Nemoj sada uvoditi autentifikaciju, novu bazu, udaljeni servis, naplatu,
  trening vlastitog modela, obradu uživo, lopte, dresnih brojeva ili cijele utakmice.

C. KORISNIČKI TIJEK PRVE VERZIJE
1. Korisnik učitava MP4 ili bira eksplicitno zadanu lokalnu datoteku.
   Pokaži trajanje, rezoluciju i dostupnu vremensku osnovu te pregled kadra.
   Upload ograniči, primjerice, na 200 MB; za veće lokalne snimke koristi putanju.
   Ispitaj može li se video stvarno otvoriti i dekodirati.
2. Korisnik bira početak i trajanje isječka. Zadano trajanje: 60 sekundi.
   Prva verzija ograničena je na najviše 180 sekundi obrade po pokretanju.
3. Opcionalno omogući jednostavno područje interesa za teren. Ako ga nema,
   jasno reci da se detektiraju osobe i da rezultat može sadržavati suce i druge.
4. Korisnik pokrene obradu. Prikaži napredak i broj obrađenih kadrova.
   Nemoj učitati cijeli dekodirani video u RAM; obrađuj ga kadar po kadar.
5. Izvezi video s okvirima, track ID-ovima i kratkim tragovima kretanja.
   Boja neka bude stabilna za isti track ID unutar iste obrade.
6. Pokaži popis privremenih ID-ova s vremenom prve/zadnje opažene detekcije
   i brojem opaženih kadrova. Ne zovi taj broj brojem stvarnih igrača.
7. Korisnik odabere track ID i vidi putanju u koordinatama slike.
   Prikaži ispravno orijentiranu sliku/osi: x udesno, y prema dolje.
8. Ponudi preuzimanje označenog videa, CSV-a i JSON metapodataka obrade.
   UI koristi hrvatske natpise i jasno stanje prazno / obrada / uspjeh / greška.

D. TOČNOST PRAĆENJA I VREMENA
- YOLO detektira osobe; tracker dodjeljuje privremene identifikatore.
  Track ID nije ime igrača, broj dresa ni jamstvo istog identiteta nakon prekida.
- Stanje trackera mora trajati kroz uzastopne kadrove iste obrade, ali se mora
  resetirati za svaku novu obradu ili novu snimku. Ne dijeli mutable tracker
  preko globalnog cachea između korisničkih sesija ili različitih videa.
- Za prikaz položaja osobe koristi sredinu donjeg ruba bounding boxa kao
  približnu točku kontakta s tlom. Sačuvaj i cijeli bounding box.
- Ako model ne vrati detekciju ili track ID, obradi to bez pada aplikacije.
- Izvozi opažene detekcije. Nemoj neopažene/predviđene položaje prikazivati
  kao stvarno izmjerene podatke. Ne spajaj putanju preko dugih prekida.
- Koordinate CSV-a trebaju biti u izvornoj dekodiranoj rezoluciji. Ako radiš
  resize ili crop za detekciju, pravilno vrati koordinate i zabilježi transformaciju.
- Sačuvaj izvorni indeks kadra i timestamp u odnosu na početak izvornog videa.
  CSV mora sadržavati stvarno korištenu vremensku osnovu. Za CFR je prihvatljiv
  frame_index/fps. Za VFR koristi pouzdane timestampove, normaliziraj uz zapis
  postupka ili jasno odbij nepodržanu analizu; nemoj prešutno pretpostaviti CFR.
- U prvoj verziji prati svaki dekodirani kadar odabranog isječka. Ne ubrzavaj
  preskakanjem kadrova uz nepromijenjene vremenske oznake i tracker postavke.
- Izlazni video mora zadržati približno isto stvarno trajanje i tempo isječka.
  Opiši podržane kodeke. Ako playback u pregledniku nije moguć, jasno odvoji
  uspješno spremljenu datoteku od neuspješnog pregleda i ponudi preuzimanje.
- Podržani ulaz prve verzije je jedan neprekinuti kadar iz nepomične kamere.
  Automatsko rješavanje TV rezova i zumiranja nije dio prve faze; objasni to.
- Detector confidence nije procjena točnosti cijele putanje. Nemoj prikazivati
  izmišljeni postotak pouzdanosti ili ukupnu udaljenost utakmice.

E. SPREMANJE I ARHITEKTURA
- Predloži minimalnu strukturu src/video_analysis s config, video_io,
  tracking, pipeline, visualization i export modulima. Prilagodi je repozitoriju.
- Za svaku obradu stvori jedinstveni run_id i zasebnu izlaznu mapu.
  Nikad ne prepisuj izvornu snimku ili raniji rezultat bez izričitog odabira.
- CSV najmanje sadrži:
  run_id, segment_id, frame_index, timestamp_s, track_id, class_name,
  confidence, x1, y1, x2, y2, foot_x_px, foot_y_px, observed.
- track_id vrijedi unutar run_id i segment_id. Ne tretiraj ga kao globalni ID.
- JSON metapodaci sadrže verziju sheme, izvor, dimenzije, FPS/timebase,
  interval obrade, model, verzije ovisnosti, tracker postavke, uređaj,
  broj obrađenih kadrova, putanje rezultata i završno stanje.
- Zasebno razlikuj neispravan video, nedostupan model, nedostajuću ovisnost,
  video bez detekcija i neuspješan zapis izlaza.
- Podaci, težine modela i veliki videozapisi ne ulaze u Git.
- Ponovno iscrtavanje Streamlit stranice ne smije samo od sebe pokrenuti
  novu obradu. Rezultati ostaju dostupni nakon odabira ID-a ili preuzimanja.
- Oslobodi čitač/pisač videa i resurse i pri pogrešci. Označi djelomične
  rezultate kao nepotpune, nemoj ih prikazati kao uspješan završetak.

F. ŠTO ODGODITI
- U ovoj fazi nema udaljenosti u metrima, km/h ni heatmape na nacrtu terena.
  Putanja u slici mora jasno koristiti piksele.
- Ne pretpostavljaj da 4 odabrane točke bilo koje panorame daju valjanu
  kalibraciju. Ne dodaj izmišljenu skalu piksel/metar.
- Automatska identifikacija momčadi, povezivanje sa stvarnim igračem,
  ručne korekcije identiteta i Supabase integracija dolaze kasnije.

G. PROVJERA I DOKUMENTACIJA
- Dodaj ciljane testove za CSV koordinate nakon promjene veličine slike,
  vremenske oznake i početni offset isječka, prazne detekcije te odvajanje
  stanja trackera između dvije obrade. Ne zahtijevaj preuzimanje modela za
  unit testove; testni doubles ne smiju se koristiti kao stvarni rezultati UI-ja.
- Provjeri da ponovno učitavanje UI-ja ne pokreće inference iznova i da izlazi
  ne prepisuju raniju obradu. Provjeri trajanje izlaznog videa.
- Ako postoji stvarna snimka, pokreni smoke test od 10–30 sekundi i pregledaj
  nekoliko kadrova na početku, sredini i kraju. Pokaži primjere CSV redaka.
- Ako stvarna snimka ili težine modela nisu dostupne, dovrši implementaciju
  i testove koji se mogu provesti, te izričito navedi da stvarna videoanaliza
  još nije provjerena. Nemoj tvrditi da radi na utakmici bez te provjere.
- Napiši docs/video_analysis.md: instalacija, pokretanje u Windows PowerShellu,
  alternativno Linux/macOS, lokacija snimke, upotreba CPU/GPU, izlazne datoteke,
  ograničenja i rješenja za tipične greške. Navedi točne potvrđene naredbe.
- Dokumentiraj izvor i uvjete korištenja odabranog modela i datasetova.
  Nemoj pretpostaviti da su svi modeli ili podaci neograničeno komercijalni.
- Ne preuzimaj cijeli dataset. Ako nedostaje snimka, navedi gdje da korisnik
  stavi jedan vlastiti ili odobreni kratki MP4.

H. KRITERIJ ZAVRŠETKA
Prva verzija je spremna za korisničku provjeru kada se može pokrenuti UI,
odabrati lokalni MP4 i vremenski isječak, provesti stvarna detekcija i tracking
kad je model dostupan, dobiti označeni video i CSV, pregledati putanja po ID-u
i ponoviti obrada bez miješanja identiteta ili prepisivanja rezultata.

Na kraju napiši: što je napravljeno, koje su datoteke promijenjene, kako točno
pokrenuti, što je stvarno testirano i što eventualno još blokira test na videu.
Završi prvu fazu prije predlaganja novih funkcija.
```

## 6. Kako upotrijebiti prompt

1. Otvori Claude Code u mapi postojećeg skautskog projekta. Ako želiš zaseban prototip, koristi novu praznu mapu.
2. Kopiraj cijeli blok iz odjeljka 5 u Claude Code. Druga je mogućnost spremiti ovaj dokument u projekt pa tražiti da pročita i izvrši odjeljak 5.
3. Ako već imaš MP4, navedi njegovu stvarnu lokalnu putanju. Nije nužno imati snimku za izradu koda, ali jest za provjeru stvarne detekcije.
4. Slijedi naredbe koje Claude provjeri za tvoje okruženje. Nemoj prepisivati postojeću konfiguraciju ili naslijepo instalirati GPU pakete.
5. Najprije isprobaj kratki isječak i pregledaj rezultat. Zahtjev za drugu fazu pošalji tek kada prvi tijek radi.

Claude Code možeš pokrenuti naredbom `claude` iz terminala otvorenog u projektnoj mapi, ako je već instaliran i prijavljen. Ovaj dokument nije izvršena aplikacija: on je plan i zadatak za implementaciju u tvojem stvarnom projektu.

## 7. Kako ocijeniti prvu verziju

| Provjera | Što pogledati |
| --- | --- |
| Stabilnost identiteta | Prati 3–5 ručno odabranih igrača tijekom 30–60 sekundi i zabilježi promjene ID-a |
| Pokrivenost | Koliko kadrova u kojima se odabrani igrač vidi ima ispravnu detekciju |
| Položaj | Jesu li donje središnje točke okvira blizu stopala, osobito pri preklapanju |
| Vrijeme | Poklapaju li se timestampovi i trajanje izlaza s odabranim isječkom |
| Ponovljena obrada | Ostaje li svaki rezultat zaseban i resetira li se tracker |
| Praktična korist | Može li trener iz označenog videa i putanje lakše opisati konkretno kretanje |

Ocjenjivanje nekoliko igrača služi početnoj provjeri. Nije dokaz opće preciznosti na drugim stadionima, kamerama ili utakmicama. Ako koristiš annotations iz datasetova, kasnije uvedi standardne tracking metrike na odvojenom testnom skupu.

## 8. Prompt za drugu fazu — kalibracija i procjena udaljenosti

Ovaj prompt koristi nakon provjere prvog MVP-a.

```text
Nadogradi postojeći Football Vision modul kalibracijom i procjenom kretanja
u metrima. Prvo pročitaj postojeći kod i rezultate provjere prve faze.

1. Podrži jedan neprekinuti isječak iz nepomične kamere. Provjeri je li ulaz
   obična perspektivna slika, fisheye ili spojena panorama. Za nepodržanu
   projekciju zadrži analizu u pikselima i obrazloži što nedostaje.
2. Za podržanu perspektivnu sliku dodaj unos stvarnih dimenzija terena i
   najmanje 4 dobro raspoređene korespondencije slike i terena, bez degeneracije.
   Predloži više točaka. Za distorziju koristi dostupnu kalibraciju/undistortion.
3. Izračunaj homografiju i nacrtaj kontrolnu projekciju linija i točaka na video.
   Četiri savršeno pogođene ulazne točke nisu dokaz točnosti. Omogući provjeru
   na dodatnim točkama koje nisu korištene za fit i prijavi pogrešku.
4. Sačuvaj kalibraciju uz konkretan video, rezoluciju, crop i geometriju kamere.
   Ako se kadar pomakne, zumira ili promijeni, ne koristi istu kalibraciju.
5. Prije metrika omogući pregled i označavanje valjanih intervala jednog igrača.
   Sačuvaj izvorne track ID-ove. Ručno povezivanje fragmentiranih ID-ova neka
   ima vremenski raspon i zapis korekcije, uz zabranu nemogućeg preklapanja.
6. Preslikaj točke stopala na teren. Zadrži sirove i filtrirane položaje.
   Filtriraj podrhtavanje unutar neprekinutog segmenta i označi sumnjive skokove.
   Ne stvaraj prijeđenu udaljenost preko rupe, scene cuta ili zamjene identiteta.
7. Računaj zbroj udaljenosti samo unutar valjanih opaženih segmenata, uz
   stvarne vremenske razlike. Brzina treba biti robusna procjena kroz vremenski
   prozor, s navedenim postavkama; ne izdvajaj šum kao rekordnu brzinu.
8. Prikaži 'Procijenjena udaljenost u praćenom intervalu', trajanje intervala,
   opaženo/valjano trajanje i udio pokrivenosti. Ne ekstrapoliraj na 90 minuta.
   Nedefinirana metrika je prazna/nedostupna, a ne broj 0.
9. Heatmapa na terenu treba označiti predstavlja li vrijeme zadržavanja ili
   gustoću opažanja. Za vrijeme zadržavanja koristi vremensko ponderiranje.
10. Dodaj testove na poznatim putanjama, vremenskim rupama, promjeni ID-a,
    nevaljanoj kalibraciji i stationary-jitter primjeru. Procijeni pogrešku na
    ručno provjerenoj ili označenoj stvarnoj sekvenci; ne izmišljaj točnost.

Na kraju navedi podržanu vrstu snimke, način provjere kalibracije, izmjerene
pogreške i ograničenja. Metri i km/h ostaju jasno označene procjene.
```

## 9. Prompt za treću fazu — povezivanje sa skautskim sustavom

```text
Poveži provjereni Football Vision modul s postojećim skautskim sustavom.
Prvo pregledaj stvarnu shemu baze, postojeće profile igrača i način autorizacije.

Omogući da korisnik ručno poveže valjani track segment s postojećim igračem.
Nemoj izjednačavati track ID s ID-em igrača u bazi. Sačuvaj run_id, izvornu
snimku, vremenski interval, korištene ID-ove, korekcije, verziju analize i
napomene o kvaliteti. Ne unositi duplikate pri ponovnom kliku na spremanje.

Na profilu igrača dodaj karticu Video analiza: označeni isječak, karta kretanja
ako postoji valjana kalibracija, procijenjene metrike s pokrivenošću i skautska
bilješka. U izvještaju razlikuj opaženi podatak, procjenu i ručnu procjenu skauta.

Koristi postojeće konvencije pohrane i migracija. Ne mijenjaj proizvodnu bazu
bez primjenjive autorizacije. Omogući lokalnu analizu i kada baza nije dostupna.
Ne mijenjaj automatski ukupnu skautsku ocjenu na temelju nepotpunih video metrika.
Provjeri identitet povezanog igrača, idempotentno spremanje i postojeće funkcije.
```

## 10. Mogući daljnji razvoj

- Momčadi i uloge: klasifikacija boje dresa s ručnom korekcijom; odvojeno golmani i suci.
- Bolja detekcija malih igrača: usporedba rezolucija/modela i tek potom ciljano dodatno treniranje.
- Taktički prikazi: prosječne pozicije i razmaci, samo kada je pokrivenost dovoljna i uz naznačen interval.
- Više snimki: odvojeni zadaci i trajan status obrade; udaljeni worker tek kad lokalni tijek postane ograničenje.
- Pouzdanost: standardne metrike detekcije i praćenja, pogreška položaja i udaljenosti prema referenci.

Prije plaćenog pilota ciljaj na jedan koristan izvještaj za jednog trenera i jasno dokumentiranu točnost na njegovoj vrsti snimke. Licencije koda, težina modela i videa treba provjeriti zasebno prije odabranog načina distribucije.

## 11. Izvori za implementaciju

Poveznice provjerene tijekom pripreme; konkretne verzije i API-je ponovno potvrditi pri instalaciji u korisničkom okruženju.

- [Ultralytics: praćenje objekata i izbor trackera](https://docs.ultralytics.com/modes/track/)
- [OpenCV: homografija i perspektivna transformacija](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)
- [SoccerTrack v2: snimke, oznake i uvjeti pristupa](https://huggingface.co/datasets/atomscott/soccertrack-v2)
- [SoccerTrack v2: opis projekta i kalibracijski podaci](https://atomscott.github.io/SoccerTrack-v2/)
- [SoccerNet: preuzimanje podataka](https://www.soccer-net.org/data)
- [Claude Code: prvi rad u projektu](https://support.claude.com/en/articles/14552382-your-first-day-in-claude-code)

Arhitektura, opseg faza i kriteriji prihvaćanja u ovom dokumentu su prijedlog za tvoj projekt, a ne jamstvo performansi navedenih biblioteka.
