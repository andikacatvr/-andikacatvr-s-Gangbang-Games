# GIRLSTA — Girl Star / Girl Gangster

Game fighting 3D bergaya retro PS2/PS3 buatan **@andikacatvr's Gangbang Games**.

- **Playable Build:** `10_Game_Prototype/GIRLSTA.html`
- **Dev Server:** `npm run dev`
- **Rebuild HTML:** `npm run build`

## Struktur Folder

| Folder | Isi |
|---|---|
| `01_references/` | Referensi: `moodboard/` (referensi awal Kristin), `screenshots/early/` (screenshot lama), `screenshots/chat/<tanggal>/` (screenshot dari chat), `screenshots/chat/map_refs/` (referensi map) |
| `02_pipelines/` | Source code game (`game_prototype/`), rig pipeline (`rig_pipeline/`), dan skrip map/karakter |
| `03_Version_Kristin/` | Model 3D Kristin (`V14`) |
| `04_Version_Sherlyn/` | Model 3D Sherlyn (`V2`) |
| `05_Version_Brittany/` | Model 3D Brittany (`V3`) |
| `06_Version_Ruth/` | Model 3D Ruth (`V7`) |
| `07_Boxing_Glove/` | Aset sarung tinju |
| `08_Map_Subway/` | Arena Station (`SUBWAY_MAP_V1.glb`, preview di `previews/`) |
| `09_Rigged_Characters/` | Karakter ter-rig + `moves.json` (dipakai langsung oleh game) |
| `10_Game_Prototype/` | Build utama game (`GIRLSTA.html`) |
| `11_Version_Jini/` | Model 3D Jini (`V15`) |
| `12_Map_Sewer/` | Arena Sewer (`SEWER_MAP_V1.glb`, preview di `previews/`) |
| `13_Map_Train/` | Arena Train (`TRAIN_MAP_V1.glb`, preview di `previews/`) |
| `14_Map_Snow/` | Arena Rain/Snow (`SNOW_MAP_V1.glb`) |
| `15_Map_Church/` | Arena Church (`CHURCH_MAP_V1.glb`) |
| `23_Map_Camp/` | Arena The Camp (`CAMP_MAP_V1.glb`): loft markas gang, listrik padam tiap ~28 dtk |
| `17_Version_Nina/` | Model 3D Nina (`V5`) & referensi |
| `18_Version_Tifa/` | Model 3D Tifa (`V1`) & referensi |
| `19_Version_Roxxane/` | Model 3D Roxxane (`V4`, croptop) & referensi |
| `20_Version_Cindy/` | Model 3D Cindy (`V6`) & referensi turnaround |
| `21_Version_Louisa/` | Model 3D Louisa (`V1`) & referensi |
| `22_NPC_Crowd/` | NPC penonton berhoodie (cowok + cewek, `V1`) & referensi; rig di `09_Rigged_Characters/NPC/` |
| `99_Archive/` | Versi lama & file tak terpakai (struktur folder sama seperti aslinya) |

## Roster Karakter

| Karakter | Model | Rig (digunakan game) |
|---|---|---|
| Kristin | `03_Version_Kristin/v14/KRISTIN_PS2_V14` | `09_Rigged_Characters/Kristin/KRISTIN_RIGGED_V6` |
| Sherlyn | `04_Version_Sherlyn/v2/SHERLYN_PS2_V2` | `09_Rigged_Characters/Sherlyn/SHERLYN_RIGGED_V3` |
| Brittany | `05_Version_Brittany/v3/BRITTANY_PS2_V3` | `09_Rigged_Characters/Brittany/BRITTANY_RIGGED_V4` |
| Ruth | `06_Version_Ruth/v7/RUTH_PS2_V7` | `09_Rigged_Characters/Ruth/RUTH_RIGGED_V6` |
| Jini | `11_Version_Jini/v15/JINI_PS2_V15` | `09_Rigged_Characters/Jini/JINI_RIGGED_V3` |
| Tifa | `18_Version_Tifa/v1/TIFA_PS2_V1` | `09_Rigged_Characters/Tifa/TIFA_RIGGED_V1` (PUNK KICKS) |
| Nina | `17_Version_Nina/v5/NINA_PS2_V5` | `09_Rigged_Characters/Nina/NINA_RIGGED_V1` |
| Roxxane | `19_Version_Roxxane/v4/ROXXANE_PS2_V4` (build_roxxane_v4.py + `MIX=0` stylize_roxxane.py = wajah foto, croptop; V1-V3 di 99_Archive) | `09_Rigged_Characters/Roxxane/ROXXANE_RIGGED_V1` (fighter ke-9, MUAY THAI) |
| Cindy | `20_Version_Cindy/v6/CINDY_PS2_V6` | `09_Rigged_Characters/Cindy/CINDY_RIGGED_V1` |
| Louisa | `21_Version_Louisa/v1/LOUISA_PS2_V1` | `09_Rigged_Characters/Louisa/LOUISA_RIGGED_V1` (fighter ke-10, WING CHUN) |
| NPC penonton | `22_NPC_Crowd/v1/NPC_MALE_PS2_V1`, `NPC_FEMALE_PS2_V1` | `09_Rigged_Characters/NPC/NPC_*_RIGGED_V1` (klip cheer, cheer2, pocket, pocket2; dipakai di semua arena) |

## Senjata jalanan (`weapon.js`)

Di setiap match (1v1 dan tawuran) ada senjata yang tergeletak di lantai, ditandai lingkaran kuning. Penonton juga sesekali melempar senjata baru ke arena.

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

## Mode TAWURAN (`gang.js`)

Tawuran antar gang di arena **Sewer**. Pilih fighter mana saja → dia datang bersama gangnya → pilih gang lawan.

| Gang | Bos | Anggota | Kekuatan lawan |
|---|---|---|---|
| CONCRETE QUEENS | Kristin | Ruth, Jini | bos + 10 |
| PIT DOLLS | Sherlyn | Tifa, Roxxane | bos + 10 |
| BLACKOUT GIRLS | Brittany | Nina, Cindy, Louisa | bos + 15 |

- Pihakmu: kamu + anggota gangmu yang bernama (dikendalikan AI) + NPC hoodie sampai total 10 anggota. Pihak lawan: bos + anggota bernamanya + NPC hoodie.
- NPC hoodie (`22_NPC_Crowd`) memakai move set fighter: kru-mu bertarung seperti kamu, kru lawan seperti bosnya. Ban lengan = warna gang.
- Ring darah di bawah setiap karakter: kuning = kamu, biru = pihakmu, merah = lawan (bos ring besar), abu-abu = bystander, oranye = bystander yang marah. Bagian putih = damage yang baru masuk.
- Bos lawan menunggu sampai kru-nya tinggal separuh, kamu mendekat, atau dia dipukul. Bos KO = menang; kamu KO = kalah.
- Kontrol sama seperti 1v1, plus **Tab** untuk ganti target. Daftar gang, anggota, nama, warna dan balancing ada di `GANGS` di `gang.js`.

## Pipeline (`02_pipelines/`)

| Folder | Fungsi |
|---|---|
| `game_prototype/` | Kode game (main.js, fighter.js, room.js = ruang interogasi, gang.js = mode TAWURAN, weapon.js = senjata jalanan, pack.mjs = build HTML) |
| `rig_pipeline/` | Rig + animasi semua fighter (`build.py` CAST/VER, `moves.py` gerakan) |
| `proportion_pipeline/` | Penyamaan proporsi badan seluruh cast |
| `<nama>_pipeline/` | Skrip build model per karakter (kristin, sherlyn, brittany, ruth, jini, nina, tifa, roxxane, cindy, louisa, npc) |
| `*_map_pipeline/`, `snow_city_pipeline/` | Skrip build arena (`camp_map_pipeline/build_camp.py 23_Map_Camp/CAMP_MAP_V1.glb` untuk The Camp) |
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
