# Prompt za Claude Code: provjera i popravak prikaza videa

U projektu `C:\Repozitorij\football-vision` obrada isječka od 30 sekundi napravi tablicu i graf putanje, ali obrađeni video ne učitava se u Streamlit aplikaciji. Pronađi uzrok i popravi ga. Nemoj se zaustaviti na prijedlogu.

Najprije pročitaj projektne upute i pregledaj `video_app.py`, `src/video_analysis/video_io.py`, `pipeline.py` i povezane dijelove izvoza. Sačuvaj postojeće korisničke izmjene, ulazne snimke i prethodne rezultate.

1. **Provjeri stvarni izlaz.** Pronađi rezultat posljednje relevantne obrade u `data/video_runs/` i utvrdi koju datoteku sučelje pokušava prikazati. Provjeri postoji li, veličinu, može li se dekodirati, trajanje, FPS, rezoluciju i kodek. Koristi `ffprobe` ako je dostupan ili dostupne alate za ono što mogu pouzdano potvrditi. Posljednja detekcija u CSV-u nije dokaz trajanja videa.

2. **Provjeri zapisivanje.** Provjeri uspješnost otvaranja `VideoWriter`-a, dimenzije kadrova, broj zapisanih kadrova i zatvaranje pisača prije prikaza. Provjeri završava li obrada prerano ili sučelje čita nepotpunu datoteku. Ne skrivaj pogreške izvoza iza poruke o uspješnoj analizi.

3. **Provjeri prikaz u Streamlitu.** Ispitaj putanju predanu u `st.video`, dostupnost datoteke nakon ponovnog iscrtavanja stranice i rukovanje privremenim datotekama. Ako koristiš otvoreni file objekt ili buffer, provjeri njegov položaj. Odabir track ID-a ne smije izbrisati rezultat ni pokrenuti novu obradu.

4. **Ako je problem kodek, napravi kompatibilan izlaz.** Ako je video spremljen kao MP4V ili drugim nepodržanim kodekom, koristi dostupan FFmpeg za zasebnu MP4 kopiju s H.264, formatom piksela `yuv420p` i opcijom `+faststart`. Provjeri podršku enkodera, uspjeh pretvorbe i dekodiranje izlaza prije prikaza. Sačuvaj izvorni rezultat. Postavljanje MIME tipa `video/mp4` samo po sebi ne mijenja kodek. Ako FFmpeg nedostaje, jasno navedi potrebnu instalaciju za moje okruženje i nemoj tvrditi da je pretvorba uspjela.

5. **Popravi UI gdje je potrebno.** Omogući pregled i preuzimanje dovršenog videa. Jasno razlikuj nedostajuću, nevaljanu i nekompatibilnu datoteku. Postojeći izlaz iskoristi za popravak reprodukcije bez ponovnog YOLO praćenja kada je moguće.

6. **Provjeri popravak.** Provjeri trajanje prema stvarno obrađenom isječku, dekodiranje i preuzimanje. Ako imaš pristup pregledniku, provjeri reprodukciju, pomicanje po videu i dostupnost videa nakon promjene ID-a. Dodaj samo ciljanu regresijsku provjeru za pronađeni uzrok i pokreni relevantne postojeće testove. HTTP 200 i prolazak unit testova nisu dokaz da se video reproducira. Ako ne možeš testirati preglednik, izričito to navedi.

Usredotoči se na izvoz i reprodukciju videa. Ne mijenjaj model, pragove detekcije, tracking ili kalibraciju bez dokaza da su uzrok.

Na kraju napiši: potvrđeni uzrok, promijenjene datoteke, što je stvarno testirano, točnu naredbu za pokretanje te treba li ponovno obraditi snimku ili je popravljena postojeća datoteka. Ako nema relevantnog MP4-a, navedi koju datoteku trebam dostaviti i odvoji hipotezu od potvrđenog uzroka.

Referenca za kompatibilnost prikaza: https://docs.streamlit.io/develop/api-reference/media/st.video
