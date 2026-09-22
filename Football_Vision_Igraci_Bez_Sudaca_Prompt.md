# Football Vision: isključivanje suca i poboljšanje praćenja

Kopiraj tekst ispod u Claude Code otvoren u `C:\Repozitorij\football-vision`.

---

Prikaz obrađenog videa sada radi. Sljedeći problem je kvaliteta detekcije i praćenja: na snimci od 60 sekundi ID-ovi se na igračima pojavljuju samo nakratko, a korisnik je vizualno prepoznao pomoćnog suca kao ID 47 u konkretnoj obradi. Želim analizirati igrače na terenu i dobiti pouzdanije putanje. Pregledaj postojeći kod, pronađi uzrok i napravi ciljane promjene, uz provjeru na istoj stvarnoj snimci.

## Dokazi iz priloženog sažetka

Sažetak `2026-09-22T13-58_export.csv` ima stupce `track_id`, `first_seen_s`, `last_seen_s`, `frame_count`.

- 31 različit ID i ukupno 316 pojavljivanja ID-ova u kadrovima. Taj zbroj nije broj različitih kadrova niti broj igrača.
- Kod 26 ID-ova razmak prve i posljednje detekcije manji je od 1 s.
- ID 47: 6,20–9,56 s, 74 kadra, raspon 3,36 s. Korisnik navodi da je to pomoćni sudac.
- U tablici nema zabilježenih ID-ova između 12,92 i 40,84 s. Posljednji zapis je na 59,84 s.
- Sažetak nema koordinate ni confidence vrijednosti. Ne dokazuje da je detektor bio prazan, da su ID-ovi zamijenjeni ili da je tracker resetiran; to treba provjeriti na izvornim rezultatima i snimci.

## 1. Pregled prije izmjena

Pročitaj projektne upute i pregledaj postojeći tracking, ROI, export i visualization kod. Utvrdi stvarni model, mapu klasa, `imgsz`, prag detekcije, `vid_stride`, tracker konfiguraciju i oblik ulaznog kadra. Sačuvaj korisničke izmjene, izvorne snimke i ranije rezultate. Sačuvaj funkcionalni H.264 pregled i postojeće ponašanje UI-ja.

Pronađi ovu snimku i odgovarajuću obradu. Ako postoje brojni kandidati, koristi metadata za povezivanje; nemoj tiho analizirati drugu snimku. Ako izvorna snimka nije dostupna, implementiraj dijagnostiku i jasno označi da uzrok još nije potvrđen.

## 2. Razdvoji detekciju, tracking i filtriranje

Na nekoliko reprezentativnih kadrova, uključujući 8., 15., 25., 35., 45. i 55. sekundu, vizualno provjeri postoje li vidljivi igrači i prepoznaje li ih detektor. Sačuvaj dijagnostičke slike s okvirima i confidence vrijednostima. Usporedi detekcije prije trackinga s dodijeljenim ID-ovima i izvezenim zapisima. Dijagnostički predict pozivi ne smiju mijenjati stanje aktivnog trackera.

Istraži posebno dio 12,92–40,84 s: jesu li igrači vidljivi, nedostaju li sirove detekcije, odbacuje li ih ROI/prag, gubi li ih tracker ili ih izvoz/UI filtrira. Provjeri koristi li crtanje na videu dodatni prag koji skriva postojeće tragove. Ne izjednačavaj nedostatak izvezenog ID-a s nedostatkom detekcije.

Provjeri da se tracker ne stvara iznova u svakom kadru, da se stanje održava između uzastopnih kadrova iste obrade i resetira između obrada. Provjeri originalne koordinate nakon cropa/resizea, redoslijed kadrova i FPS. Zabilježi broj dekodiranih i analiziranih kadrova te broj kadrova bez opaženog track ID-a.

## 3. Isključivanje pomoćnog suca

Opći detektor klase `person` sam po sebi ne razlikuje igrača i suca. Nemoj trajno hardkodirati `track_id != 47`: identifikatori se mijenjaju između obrada.

A. Za postojeću obradu omogući ručno označavanje traga kao `sudac` ili `isključen iz analize`. Korekciju veži uz `run_id`, segment i track ID, uz vremenski raspon ako je potrebno. Sačuvaj izvorne zapise i odvojene oznake korekcija. Izričito navedi da je to ručna oznaka; ne pripisuj je svim budućim pojavama istog broja ID-a. Prema odabranom filtru uskladi tablicu, graf i eventualni ponovno renderirani označeni video bez ponovnog inferencea kada postoje potrebni zapisi. Već spremljeni MP4 nije izmijenjen samo promjenom tablice; to jasno prikaži.

B. Za nove obrade iskoristi postojeći ROI ili dodaj jednostavan poligonalni ROI koji prati vidljivu granicu terena. Koristi približnu točku stopala, odnosno donju sredinu bounding boxa, za određivanje je li osoba na terenu. Omogući pregled poligona na stvarnom kadru i podesivu malu toleranciju uz liniju. Provjeri da ne odbacuje igrače uz aut-liniju i golmane. Sačuvaj i jasno evidentiraj razloge filtriranja.

Filtriranje ROI-jem može isključiti pomoćnog suca izvan terena, ali ne razlikuje glavnog suca unutar terena od igrača. Ne tvrdi da su svi suci automatski uklonjeni. Ako se kamera pomiče ili zumira, ne primjenjuj fiksni poligon kao da granice terena ostaju na istim pikselima. Podrži samo valjani interval ili traži novo označavanje.

## 4. Poboljšanje kvalitete prema utvrđenom uzroku

Ako se većina igrača gubi već na detekciji, najprije popravi taj korak. Provjeri postaju li udaljeni igrači premali nakon smanjivanja široke snimke. Na istom kratkom uzorku izmjeri učinak veće ulazne rezolucije, primjerice 960 ili 1280 ako ih trenutna instalacija podržava. Ako to nije dovoljno, usporedi postojeći model s umjereno većim kompatibilnim službenim modelom. Ne mijenjaj istovremeno sve postavke niti obećavaj poboljšanje bez vizualne provjere. Zabilježi i vrijeme obrade.

Prag detekcije namjesti prema opaženim confidence vrijednostima i lažnim detekcijama. Provjeri njegov odnos s pragovima ByteTracka: detekcije koje su odbačene prije trackera on ne može iskoristiti. Ne pokušavaj nadomjestiti nedostajuće detekcije samo povećanjem track buffera. Predviđene ili interpolirane položaje nemoj predstavljati kao opažene detekcije.

Ako su detekcije dobre, a ID-ovi nestabilni, tek tada ciljano provjeri povezivanje i tracker postavke. Automatsko prepoznavanje brojeva dresova, složena klasifikacija timova i trening novog modela nisu prvi korak ovog popravka.

## 5. Provjera i isporuka

Prvo usporedi početno i popravljeno stanje na istom kratkom isječku. Ručno odaberi 3–5 jasno vidljivih igrača i provjeri pokrivenost te promjene ID-a; nemoj procijeniti stabilnost samo iz broja track ID-ova. Smanjen broj ID-ova može nastati i pogrešnim spajanjem osoba.

Provjeri pomoćnog suca, igrača uz liniju i golmana, ispravnost koordinata ROI-ja te odvojenost korekcija između obrada. Dodaj ciljane testove za nove rizike filtriranja i pokreni relevantne postojeće testove. Ponovi 60-sekundni test tek kada kratki uzorak pokaže da je izmjena korisna.

Sačuvaj puni CSV po kadrovima uz sažetak. Puni izvoz treba sadržavati vrijeme, track ID, confidence, bounding box i točku stopala te informacije o isključenju. Izvezene jedinice ostaju pikseli. Prikaži kvalitetu kao izmjerene podatke s navedenim načinom provjere, ne kao izmišljeni postotak točnosti.

Na kraju napiši potvrđeni uzrok ili preostalu neizvjesnost, promijenjene datoteke, kako u UI-ju isključiti trag/označiti teren, korištene postavke te stvarnu usporedbu prije i poslije. Ako alat za preglednik koristiš za provjeru, radi samo u lokalnoj Football Vision aplikaciji u okviru odobrenih dopuštenja.

---

Službene reference:
- https://docs.ultralytics.com/modes/predict/
- https://docs.ultralytics.com/modes/track/

Napomena za korisnika: ovaj dokument je zadatak za implementaciju i provjeru u tvojem projektu. Iz samog sažetka CSV-a nije moguće potvrditi točan uzrok nestajanja ID-ova.
