# ALB-HTR v9

Lexues eksperimental për një rresht dorëshkrimi në shqip. Punon në CPU, pa internet pas instalimit, pa API dhe pa korrigjim nga model gjenerues. Nuk ndan faqet në rreshta. Jepi një prerje të vetme ku shihen shkronjat e plota dhe shenjat sipër e poshtë tyre.

## Përdorimi

Shkarko të gjithë [versionin nga GitHub](https://github.com/EndritHasani7/ALB-HTR/archive/refs/heads/main.zip) dhe shpaketoje. Nga dosja që përmban lexo.py, në një mjedis Python 3.11 me varësitë e treguara përdor këto komanda.

```shell
python -m pip install -r requirements.txt
python -B lexo.py rreshti.png
```

Mund të japësh disa figura në të njëjtën komandë. Për ripërdorim të modelit brenda Python përdor këtë shembull.

```python
from PIL import Image
from lexo import Reader

reader = Reader()
with Image.open("rreshti.png") as im:
    print(reader.read(im))
```

## Çfarë është matur

Saktësia llogaritet si 100 × (1 − CER), me distancë Levenshtein mbi karakteret Unicode NFC, përfshirë hapësirat dhe pikësimin. Rezultatet janë për versionin e shpërndarë me një rrjet të vetëm dhe dekodim statistikor. V8 përdorte kombinimin e disa rrjeteve.

| Kampioni | Rreshta | v8 | v9 |
|---|---:|---:|---:|
| 7 fletore të rezervuara, 3 185 karaktere | 84 | 83,70% | 83,67% |
| 19 grupe jashtë zhvillimit, 8 048 karaktere | 202 | 84,11% | 84,42% |
| Të 22 grupet, përfshirë grupe të validimit | 233 | 83,36% | 83,39% |

Kampionet mbivendosen. Në provën kryesore v9 bëri 520 gabime kundrejt 519 për v8. Intervali orientues 95% i ndryshimit sipas 5 000 rimostrimeve të shtatë grupeve është nga −1,20 deri në +1,17 pikë përqindjeje. Nuk kemi dëshmi për rritje të qëndrueshme të saktësisë së përgjithshme. Në 202 rreshtat, norma e gabimeve në fjalë kaloi nga 39,97% në 40,77%.

| Shenja | Raste të gjetura nga v8 | Raste të gjetura nga v9 | Sa herë e dha v9 |
|---|---:|---:|---:|
| ç | 8/17 | 9/17 | 10 |
| rr | 20/35 | 23/35 | 30 |
| xh | 1/6 | 1/6 | 1 |

Këto numërime janë mbi 202 rreshta pas rreshtimit të karaktereve, pa dalluar shkronjat e mëdha nga të voglat kur numërohet përputhja. Prova kryesore nuk përmban asnjë rast të xh. Referencat janë paraprake, me asistencë AI gjatë përgatitjes, pa verifikim të plotë nga dy lexues. Kampioni është ripërdorur për matjet e versioneve të mëparshme. Identitetet e shkruesve mbështeten në të dhënat e katalogut. Këto rezultate nuk garantojnë saktësi në dorëshkrime të reja.

## Trajnimi dhe kufizimet

Rrjet konvolucional me tri shtresa BiLSTM dhe CTC, 4 040 583 parametra. Dy epoka ritrajnimi nga v8 me 3 955 prerje shqip me etiketa paraprake, 1 089 në anglisht nga IAM dhe 1 129 figura shqip pa etiketa për konsistencën gjatë trajnimit. Shtesat shqip janë 10 rreshta dhe 6 fragmente nga dy burime të atribuuara. Disa prej tyre kishin shërbyer në prova historike jashtë kampionit aktual. U rrit pesha për ç, rr dhe xh. Vetëm 26 rreshta trajnimi përmbanin xh. Peshat dhe parametrat e dekodimit u përzgjodhën me 29 rreshta validimi. Tabelat e gjuhës u rindërtuan nga burime publike.

Për përdorim kërkimor jokomercial. Verifikoje rezultatin me figurën origjinale. Lexo [burimet dhe kushtet](NOTICE.md). Paketa nuk përmban skanime ose skedarë me transkriptime trajnimi apo testimi.

## English

Offline Albanian handwriting recognition for individual cropped lines. Install the requirements and run the example above. The primary seven-notebook benchmark reached 83.67% character accuracy. References are provisional. Review all output against the source. See [sources and terms](NOTICE.md) for research use.
