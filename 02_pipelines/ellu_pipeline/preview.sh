# preview.sh glb out_prefix : render the views used for checking a build and join them into <out_prefix>_sheet.png / <out_prefix>_head.png
B="/c/Program Files/Blender Foundation/Blender 5.2/blender.exe"
"$B" -b -P render.py -- "$1" "$2" front,threeq,side,back,h_front,h_3q,h_side,h_back > /dev/null 2>&1
python sheet.py "$2" "$2_sheet.png" front,threeq,side,back && python sheet.py "$2" "$2_head.png" h_front,h_3q,h_side,h_back
