# The NY War Gang

Game fighting 3D bergaya retro PS2/PS3 buatan **@andikacatvr's Gangbang Games**.

- **Playable Build:** `10_Game_Prototype/GIRLSTA.html`
- **Dev Server:** `npm run dev`
- **Rebuild HTML:** `npm run build`

## Struktur Folder

| Folder | Isi |
|---|---|
| `01_references/` | Referensi: `moodboard/` (referensi awal Kristin), `screenshots/early/` (screenshot lama), `screenshots/chat/<tanggal>/` (screenshot dari chat), `screenshots/chat/map_refs/` (referensi map) |
| `02_pipelines/` | Source code game (`game_prototype/`), rig pipeline (`rig_pipeline/`), dan skrip map/karakter |
| `Characters_Female/` | Semua karakter **cewek** (model 3D + referensi), satu subfolder per karakter: `03_Version_Kristin`, `04_Version_Sherlyn`, `05_Version_Brittany`, `06_Version_Ruth`, `11_Version_Jini`, `17_Version_Nina`, `18_Version_Tifa`, `19_Version_Roxxane`, `20_Version_Cindy`, `21_Version_Louisa`, `22_Version_Kirana` |
| `Characters_Male/` | Semua karakter **cowok** (model 3D + referensi): `24_Version_Lucius`, `25_Version_Mikell`, `26_Version_Lee`, `27_Version_Steve`, `29_Version_Jacob` |
| `07_Boxing_Glove/` | Aset sarung tinju |
| `08_Map_Subway/` | Arena Station (`SUBWAY_MAP_V1.glb`, preview di `previews/`) |
| `09_Rigged_Characters/` | Karakter ter-rig + `moves.json` (dipakai langsung oleh game) |
| `10_Game_Prototype/` | Build utama game (`GIRLSTA.html`) |
| `12_Map_Sewer/` | Arena Sewer (`SEWER_MAP_V1.glb`, preview di `previews/`) |
| `13_Map_Train/` | Arena Train (`TRAIN_MAP_V1.glb`, preview di `previews/`) |
| `14_Map_Snow/` | Arena Rain/Snow (`SNOW_MAP_V1.glb`) |
| `15_Map_Church/` | Arena Church (`CHURCH_MAP_V1.glb`) |
| `23_Map_Camp/` | Arena The Camp (`CAMP_MAP_V1.glb`): loft markas gang, listrik padam tiap ~28 dtk |
| `22_NPC_Crowd/` | NPC penonton berhoodie (cowok + cewek, `V1`) & referensi; rig di `09_Rigged_Characters/NPC/` |
| `99_Archive/` | Versi lama & file tak terpakai (struktur folder sama seperti aslinya) |

## Roster Karakter

### Cewek (`Characters_Female/`)

| Karakter | Model | Rig (digunakan game) |
|---|---|---|
| Kristin | `Characters_Female/03_Version_Kristin/v15/KRISTIN_PS2_V15` (V14 + `kristin_pipeline/tame_hair.py`: ujung rambut samping jatuh lurus, tidak mekar) | `09_Rigged_Characters/Kristin/KRISTIN_RIGGED_V7` |
| Sherlyn | `Characters_Female/04_Version_Sherlyn/v2/SHERLYN_PS2_V2` | `09_Rigged_Characters/Sherlyn/SHERLYN_RIGGED_V3` |
| Brittany | `Characters_Female/05_Version_Brittany/v3/BRITTANY_PS2_V3` | `09_Rigged_Characters/Brittany/BRITTANY_RIGGED_V4` |
| Ruth | `Characters_Female/06_Version_Ruth/v8/RUTH_PS2_V8` (V7 + `ruth_pipeline/ruth_v8.py`: hoodie dirapikan, celana training hitam panjang ganti celana pendek merah) | bukan fighter lagi: jadi NPC penonton `09_Rigged_Characters/NPC/NPC_RUTH_RIGGED_V1` (rig fighter `Ruth/RUTH_RIGGED_V7` masih ada, tidak dipakai game) |
| Jini | `Characters_Female/11_Version_Jini/v18/JINI_PS2_V18` (V17 + `jini_pipeline/fix_face_shadow.py`: bayangan + helai rambut yang ke-bake di wajah dihapus) | `09_Rigged_Characters/Jini/JINI_RIGGED_V5` |
| Tifa | `Characters_Female/18_Version_Tifa/v1/TIFA_PS2_V1` | `09_Rigged_Characters/Tifa/TIFA_RIGGED_V1` (PUNK KICKS) |
| Nina | `Characters_Female/17_Version_Nina/v5/NINA_PS2_V5` | `09_Rigged_Characters/Nina/NINA_RIGGED_V1` |
| Roxxane | `Characters_Female/19_Version_Roxxane/v4/ROXXANE_PS2_V4` (build_roxxane_v4.py + `MIX=0` stylize_roxxane.py = wajah foto, croptop; V1-V3 di 99_Archive) | bukan fighter lagi: jadi NPC penonton `09_Rigged_Characters/NPC/NPC_ROXXANE_RIGGED_V1` (rig fighter lama `Roxxane/ROXXANE_RIGGED_V1` masih ada tapi tidak dipakai game) |
| Cindy | `Characters_Female/20_Version_Cindy/v6/CINDY_PS2_V6` | `09_Rigged_Characters/Cindy/CINDY_RIGGED_V1` |
| Louisa | `Characters_Female/21_Version_Louisa/v1/LOUISA_PS2_V1` | bukan fighter lagi: jadi NPC penonton `09_Rigged_Characters/NPC/NPC_LOUISA_RIGGED_V1` (rig fighter `Louisa/LOUISA_RIGGED_V1` masih ada, tidak dipakai game) |
| Kirana | `Characters_Female/22_Version_Kirana/v1/KIRANA_PS2_V1` (bob cokelat gelap belah tengah, jaket hitam ritsleting kerah berdiri + print abu di dada + peplum, ikat pinggang buckle emas, jeans hitam flare + bordir emas di paha, ankle boot hitam) | `09_Rigged_Characters/Kirana/KIRANA_RIGGED_V1` (fighter ke-15, TAEKWONDO, anggota CONCRETE QUEENS) |
| Ellu | `Characters_Female/28_Version_Ellu/v1/ELLU_PS2_V1` (`02_pipelines/ellu_pipeline`: prep_ellu.py + build_ellu.py, cuma referensi depan. Rambut cokelat gelap ditarik ke belakang + ponytail di bahu kiri, tank top hitam kerah kotak, belt studs 3 baris, hotpants denim, garter studs di paha kanan, stocking hitam se-paha, sneakers high-top hitam, wristband studs + sarung tangan fingerless di tangan kanan, wristband + gelang di tangan kiri) | bukan fighter: jadi NPC penonton `09_Rigged_Characters/NPC/NPC_ELLU_RIGGED_V1` |

### Cowok (`Characters_Male/`)

| Karakter | Model | Rig (digunakan game) |
|---|---|---|
| Lucius | `Characters_Male/24_Version_Lucius/v1/LUCIUS_PS2_V1` (botak, pucat, jaket kulit + kerah bulu, celana flare patchwork, boots platform, sarung tangan fingerless) | `09_Rigged_Characters/Lucius/LUCIUS_RIGGED_V1` (fighter ke-11, BARE KNUCKLE, bos NIGHT CROWS) |
| Mikell | `Characters_Male/25_Version_Mikell/v1/MIKELL_PS2_V1` (anak SMA: rambut ikal tebal, kemeja putih lengan pendek + badge sekolah, celana abu-abu, sneakers kanvas hitam; tas dihapus) | `09_Rigged_Characters/Mikell/MIKELL_RIGGED_V1` (fighter ke-12, PENCAK SILAT, anggota NIGHT CROWS) |
| Lee | `Characters_Male/26_Version_Lee/v1/LEE_PS2_V1` (berandalan Jepang: rambut hitam jabrik, gakuran hitam terbuka + kerah berdiri + 6 kancing kuningan, kemeja garis gelap, kalung salib, anting, celana hitam super lebar, sepatu hitam tebal) | `09_Rigged_Characters/Lee/LEE_RIGGED_V1` (fighter ke-13, KENKA KARATE, anggota NIGHT CROWS) |
| Steve | `Characters_Male/27_Version_Steve/v1/STEVE_PS2_V1` (cowok tinggi kurus: rambut pendek berantakan, jaket kulit hitam kerah tegak melebar + 3 kancing, celana kulit hitam lurus, boot hitam chunky; kepala dibesarkan 1.22x ke proporsi cast) | `09_Rigged_Characters/Steve/STEVE_RIGGED_V1` (fighter ke-14, SAVATE, anggota NIGHT CROWS) |
| Jacob | `Characters_Male/29_Version_Jacob/v1/JACOB_PS2_V1` (`02_pipelines/jacob_pipeline`: prep_jacob.py + build_jacob.py, cuma referensi depan A-pose, kepala dibesarkan 1.07x. Rambut hitam shaggy berantakan + poni acak sampai alis + helaian samping sampai rahang, wajah lebar rahang lurus (landmark diukur ulang), tank top putih rib kerah U + tali lebar, 2 kalung rantai emas, tato kecil di kedua bahu + bawah tulang selangka, celana training navy lebar + list merah di jahitan luar, sneakers kulit putih chunky low-top) | `09_Rigged_Characters/Jacob/JACOB_RIGGED_V1` (fighter ke-16, STREET BOXING, anggota NIGHT CROWS) |

### NPC (campur)

| Karakter | Model | Rig (digunakan game) |
|---|---|---|
| NPC penonton | `22_NPC_Crowd/v1/NPC_MALE_PS2_V1`, `NPC_FEMALE_PS2_V1` | `09_Rigged_Characters/NPC/NPC_*_RIGGED_V1` (klip cheer, cheer2, pocket, pocket2; dipakai di semua arena) |
| Ellu (penonton) | `Characters_Female/28_Version_Ellu/v1/ELLU_PS2_V1` | `09_Rigged_Characters/NPC/NPC_ELLU_RIGGED_V1` (`ONLY=NPC_ELLU python ../npc_pipeline/rig_npc.py ../../09_Rigged_Characters/NPC` dari `rig_pipeline`; satu Ellu bersorak di barisan depan tiap arena, lihat `ELLU` di `main.js`) |
| Roxxane (penonton) | `Characters_Female/19_Version_Roxxane/v4/ROXXANE_PS2_V4` | `09_Rigged_Characters/NPC/NPC_ROXXANE_RIGGED_V1` (`ONLY=NPC_ROXXANE`; bersorak di spot sorak kedua tiap arena, lihat `ROXX` di `main.js`) |
| Ruth (penonton) | `Characters_Female/06_Version_Ruth/v8/RUTH_PS2_V8` | `09_Rigged_Characters/NPC/NPC_RUTH_RIGGED_V1` (`ONLY=NPC_RUTH`; tangan di saku hoodie di spot 'p' pertama tiap arena, lihat `RUTH` di `main.js`) |
| Louisa (penonton) | `Characters_Female/21_Version_Louisa/v1/LOUISA_PS2_V1` | `09_Rigged_Characters/NPC/NPC_LOUISA_RIGGED_V1` (`ONLY=NPC_LOUISA`; bersorak di spot sorak ketiga tiap arena, lihat `LOU` di `main.js`) |

## Rasa bertarung (gaya Def Jam)

- **Serangan nggak auto kena.** Pukulan cuma ngunci arah di awal ancang-ancang, dengan batas putaran (light 6 rad/s, heavy 3,2 rad/s), dan lunge-nya kecil. Biar kena, lawan harus ada di koridor sempit di depan badan (light 0,44 m, heavy/tendangan 0,48 m). Diaturnya di `attack()`/`rec()` di `fighter.js` dan `hit1()` di `main.js`.
- **Dodge (O) plus arah ke samping** ngehindarin light, heavy dan grab.
- **Pukulan meleset ada hukumannya.** Recovery-nya lebih lama (light +0,11 detik, grab +0,12, heavy/skill +0,18), jadi bisa dibalas.
- **Gerak lebih halus.** Rotasi badan di-smooth secara visual (nggak ada putar instan), dan transisi keluar dari heavy/skill lebih panjang.
- **Bantingan (throw):** kamera samping yang rendah, posisi masuk yang halus, slow-mo di finisher, dan karakter memantul plus debu waktu jatuh ke lantai.

## Lari bebas & kerumunan (`crowd.js`)

- **Arena bebas.** Di Subway, Snow, Church dan Camp lo bisa lari ke seluruh lantai map, nggak cuma di jalur tarung. Batasnya dibaca dari *walk mask* di `24_Walk_Masks/`: putih = lantai, hitam = halangan (tembok, bangku, tiang), merah = jurang/rel. Mask-nya dibuat oleh `02_pipelines/walk_pipeline/bake_walk.py` dari GLB map, dan bisa dirapikan manual di program gambar apa aja. Kalau dilempar ke tembok atau bangku, karakter kena wall slam. Sewer dan Train tetap pakai kotak lama.
- **Kerumunan = tembok karet.** Penonton yang berdiri di lantai mendorong karakter keluar pelan-pelan dan nggak bisa ditembus.
- **Ditarik lalu didorong.** Kalau karakter maksa masuk, lari nabrak, atau dilempar ke kerumunan, salah satu penonton narik dia lalu dorong balik ke arah lawan. Karakter tetap bisa dipukul lawan selama itu. Animasi `shove` untuk NPC berkerudung ada di `npc_pipeline/rig_npc.py`.
- **Darah ala Def Jam.** Tiap pukulan cuma ngurangin darah permanen 40%. Sisanya tetap kelihatan sebagai potongan merah di bar, lalu terisi lagi (8% darah maks per detik) kalau karakter nggak kena pukul selama 1.8 detik. Kombo terus-terusan bikin darahnya nggak sempat balik. Angkanya ada di `KEEP`, `REG`, `REDELAY` di `fighter.js`.

## Senjata jalanan (`weapon.js`)

Di setiap match (1v1 dan war gang) ada senjata yang tergeletak di lantai, ditandai lingkaran kuning. Penonton juga sesekali melempar senjata baru ke arena.

- **Pungut:** tombol **Grab** (L) waktu berdiri di dekat senjata.
- **Pukul:** **J/K** waktu pegang senjata. Light berupa forehand, backhand, lalu bacokan dari atas. Heavy berupa hantaman dua tangan.
- **Lempar:** **Grab** lagi waktu masih pegang senjata.
- **Lepas dari tangan:** senjata jatuh kalau yang megang kena knockdown, ke-grab, atau KO.
- **Patah:** tiap pukulan mengurangi ketahanan senjata sampai akhirnya patah. Botol langsung pecah di pukulan pertama.

| Senjata | Damage | Jangkauan | Tahan |
|---|---|---|---|
| Baseball bat | x1.45 | +0.45 m | 9 |
| Linggis (crowbar) | x1.65 | +0.45 m | 14 |
| Pipa besi | x1.55 | +0.35 m | 11 |
| Plang STOP | x1.9 | +0.75 m | 6 (heavy = launch, lebih lambat) |
| Botol | x2.4 | +0.1 m | 1 |

Angka-angka ini ada di `ARMS` di `weapon.js`. Animasinya (`wpn1/2/3`, `wpnH`, `wThrow`, `pickup`) ada di `rig_pipeline/moves.py`. Kalau animasinya diubah, jalankan `python build.py ../../09_Rigged_Characters` dari folder `rig_pipeline`.

## Character Select

Fighter dibagi dua tab: **FEMALE** dan **MALE** (field `sex: 'F' | 'M'` di `INFO`, `fighter.js`). Ganti tab dengan klik tab, **Q/E** atau **Tab**; panah bergerak di dalam tab yang terbuka. Fighter baru: tambahkan `sex` di `INFO`, nama di `cast` (`pack.mjs`), portrait 160x160 di `game_prototype/portraits/`, lalu `CAST`/`VER` (`rig_pipeline/build.py`) dan stance/moves (`moves.py`).

## Mode WAR GANG (`gang.js`)

War gang antar gang di arena **Sewer**. Pilih fighter mana saja → dia datang bersama gangnya → pilih gang lawan.

| Gang | Bos | Anggota | Kekuatan lawan |
|---|---|---|---|
| CONCRETE QUEENS | Kristin | Jini, Kirana | bos + 10 |
| PIT DOLLS | Sherlyn | Tifa | bos + 10 |
| BLACKOUT GIRLS | Brittany | Nina, Cindy | bos + 15 |
| NIGHT CROWS | Lucius | Mikell, Lee, Steve, Jacob | bos + 12 |

- Pihakmu: kamu + anggota gangmu yang bernama (dikendalikan AI) + NPC hoodie sampai total 10 anggota. Pihak lawan: bos + anggota bernamanya + NPC hoodie.
- NPC hoodie (`22_NPC_Crowd`) memakai move set fighter: kru-mu bertarung seperti kamu, kru lawan seperti bosnya. Ban lengan = warna gang.
- Ring darah di bawah setiap karakter: kuning = kamu, biru = pihakmu, merah = lawan (bos ring besar), abu-abu = bystander, oranye = bystander yang marah. Bagian putih = damage yang baru masuk.
- Bos lawan menunggu sampai kru-nya tinggal separuh, kamu mendekat, atau dia dipukul. Bos KO = menang; kamu KO = kalah.
- Kontrol sama seperti 1v1, plus **Tab** untuk ganti target. Daftar gang, anggota, nama, warna dan balancing ada di `GANGS` di `gang.js`.

## Pipeline (`02_pipelines/`)

| Folder | Fungsi |
|---|---|
| `game_prototype/` | Kode game (main.js, fighter.js, room.js = ruang interogasi, gang.js = mode WAR GANG, weapon.js = senjata jalanan, crowd.js = kerumunan karet, pack.mjs = build HTML) |
| `rig_pipeline/` | Rig + animasi semua fighter (`build.py` CAST/VER, `moves.py` gerakan) |
| `proportion_pipeline/` | Penyamaan proporsi badan seluruh cast |
| `<nama>_pipeline/` | Skrip build model per karakter (kristin, sherlyn, brittany, ruth, jini, nina, tifa, roxxane, cindy, louisa, lucius, npc) |
| `*_map_pipeline/`, `snow_city_pipeline/` | Skrip build arena (`camp_map_pipeline/build_camp.py 23_Map_Camp/CAMP_MAP_V1.glb` untuk The Camp) |
| `lucius_pipeline/` | Lucius: `prep_lucius.py` (potong tampak depan/belakang + close-up wajah dari turnaround) → `build_lucius.py <fb.png> <out.glb> [1024]` → `preview.sh` (render Blender) |
| `mikell_pipeline/` | Mikell: `prep_mikell.py` (frame dari foto depan berlatar putih, skala dari dagu ke telapak) + `build_mikell.py` (hanya foto depan: tali & tas di-inpaint keluar dari foto, belakang dicat dari warna bahan; rambut = shell ikal di atas kepala) + `preview.sh` |
| `lee_pipeline/` | Lee: `prep_lee.py` (sheet turnaround → frame depan/belakang; render depan `Lee_front.png` = sumber cat wajah, rambut & badan, kulit diturunkan ke tone sheet, belakang digelapkan) + `build_lee.py` (kepala generik di-warp ke landmark render depan, garis rahang diukur dari render; rambut = shell + ~300 kartu spike alpha; kaki celana dijaga satu sisi biar rig bisa nekuk lutut) + `preview.sh` |
| `steve_pipeline/` | Steve: `prep_steve.py` (frame dari foto depan berlatar putih, skala dari dagu ke telapak, kepala dibesarkan 1.22x di sekitar dagu) + `build_steve.py` (hanya foto depan; belakang jaket & celana = kulit sintetis berurat dari warna foto; rambut = shell pendek yang menipis ke bawah, telinga terpisah; tengkuk turun mulus tanpa lipatan) + `preview.sh` |
| `kirana_pipeline/` | Kirana: `prep_kirana.py` (sheet turnaround → frame depan/belakang/samping + close-up wajah) + `build_kirana.py` (lebar dari tampak depan, kedalaman dari tampak samping, cat belakang dari tampak belakang, wajah dari close-up yang di-register SIFT; kepala cewek dari Louisa, rambut bob dengan ujung alpha) + `preview.sh` |
| `boxing_glove_pipeline/` | Skrip sarung tinju |

## Menjalankan Secara Lokal

```bash
npm install
npm run dev
```

Build ulang file tunggal HTML:

```bash
npm run build
```

---
© **@andikacatvr's Gangbang Games**
