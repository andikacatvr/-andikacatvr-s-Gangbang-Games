// npm run build  -> one self-contained html.  build() is shared with dev.mjs
import fs from 'fs'; import path from 'path'; import { fileURLToPath } from 'url'; import * as esbuild from 'esbuild';
export const here = path.dirname(fileURLToPath(import.meta.url)), root = path.join(here, '..', '..');
const rig = '09_Rigged_Characters/', b64 = f => fs.readFileSync(path.join(root, f)).toString('base64');
const newest = n => { const v = fs.readdirSync(path.join(root, rig, n)).map(f => +(/_RIGGED_V(\d+)_HD\.glb$/.exec(f) || [])[1]).filter(Boolean); return `${rig}${n}/${n.toUpperCase()}_RIGGED_V${Math.max(...v)}_HD.glb`; };
export async function build(extra = '') {
  const js = (await esbuild.build({ entryPoints: [path.join(here, 'main.js')], bundle: true, write: false, minify: true, format: 'iife', target: 'es2022', logLevel: 'silent' })).outputFiles[0].text.replaceAll('</script', '<\\/script');
  const data = [['map', b64('08_Map_Subway/SUBWAY_MAP_V1.glb')], ['sewer', b64('12_Map_Sewer/SEWER_MAP_V1.glb')], ['train', b64('13_Map_Train/TRAIN_MAP_V1.glb')], ['snow', b64('14_Map_Snow/SNOW_MAP_V1.glb')], ['church', b64('15_Map_Church/CHURCH_MAP_V1.glb')], ['gloves', b64('07_Boxing_Glove/BOXING_GLOVES_V1.glb')], ...['Kristin', 'Sherlyn', 'Brittany', 'Ruth', 'Jini', 'Tifa', 'Nina'].map(n => ['c_' + n, b64(newest(n))]), ['moves', fs.readFileSync(path.join(root, rig, 'moves.json'), 'utf8')]].map(([i, d]) => `<script type="application/octet-stream" id="${i}">${d}</script>`).join('\n');
  return fs.readFileSync(path.join(here, 'index.html'), 'utf8').replace('<!--DATA-->', () => data + extra).replace('/*GAME*/', () => js);
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) { const out = process.argv[2]; if (!out) throw Error('usage: node pack.mjs out.html'); const html = await build(); fs.writeFileSync(out, html); console.log(`Jadi: ${out} (${(html.length / 1e6).toFixed(1)} MB)`); }
