# GIRLSTA — Girl Star / Girl Gangster

Game fighting 3D bergaya retro PS2/PS3 buatan **@andikacatvr's Gangbang Games**.

- **Playable Build:** `10_Game_Prototype/GIRLSTA.html`
- **Dev Server:** `npm run dev`
- **Rebuild HTML:** `npm run build`

## Struktur Folder

| Folder | Isi |
|---|---|
| `01_references/` | Referensi karakter & screenshot |
| `02_pipelines/` | Source code game (`game_prototype/`), rig pipeline (`rig_pipeline/`), dan skrip map/karakter |
| `03_Version_Kristin/` | Model 3D Kristin (`V14`) |
| `04_Version_Sherlyn/` | Model 3D Sherlyn (`V2`) |
| `05_Version_Brittany/` | Model 3D Brittany (`V3`) |
| `06_Version_Ruth/` | Model 3D Ruth (`V7`) |
| `07_Boxing_Glove/` | Aset sarung tinju |
| `08_Map_Subway/` | Arena Station (`SUBWAY_MAP_V1.glb`) |
| `09_Rigged_Characters/` | Karakter ter-rig + `moves.json` (dipakai langsung oleh game) |
| `10_Game_Prototype/` | Build utama game (`GIRLSTA.html`) |
| `11_Version_Jini/` | Model 3D Jini (`V15`) |
| `12_Map_Sewer/` | Arena Sewer (`SEWER_MAP_V1.glb`) |
| `13_Map_Train/` | Arena Train (`TRAIN_MAP_V1.glb`) |
| `14_Map_Snow/` | Arena Rain/Snow (`SNOW_MAP_V1.glb`) |
| `15_Map_Church/` | Arena Church (`CHURCH_MAP_V1.glb`) |
| `17_Version_Nina/` | Model 3D Nina (`V1`) |
| `18_Version_Tifa/` | Model 3D Tifa & referensi |

## Roster Karakter

| Karakter | Model | Rig (digunakan game) |
|---|---|---|
| Kristin | `03_Version_Kristin/v14/KRISTIN_PS2_V14` | `09_Rigged_Characters/Kristin/KRISTIN_RIGGED_V6` |
| Sherlyn | `04_Version_Sherlyn/v2/SHERLYN_PS2_V2` | `09_Rigged_Characters/Sherlyn/SHERLYN_RIGGED_V3` |
| Brittany | `05_Version_Brittany/v3/BRITTANY_PS2_V3` | `09_Rigged_Characters/Brittany/BRITTANY_RIGGED_V4` |
| Ruth | `06_Version_Ruth/v7/RUTH_PS2_V7` | `09_Rigged_Characters/Ruth/RUTH_RIGGED_V6` |
| Jini | `11_Version_Jini/v15/JINI_PS2_V15` | `09_Rigged_Characters/Jini/JINI_RIGGED_V3` |
| Nina | `17_Version_Nina/v1/NINA_PS2_V1` | Belum di-rig |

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
