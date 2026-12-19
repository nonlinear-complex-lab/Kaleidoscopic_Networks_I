#!/bin/sh
set -eu
mkdir -p media
for k in 1 2;do
if [ $k = 1 ];then name=Movie;rate=337k;else name=3D;rate=505k;fi
for i in 1 2;do
out=media/Movie${k}.mov
if [ $i = 1 ];then out=/dev/null; fi
ffmpeg -nostdin -loglevel error -y -i KN_I_$name.mp4 -vf 'fps=20' -c:v libx264 -threads 2 -preset medium -pix_fmt yuv420p -an -b:v $rate -pass $i -passlogfile media/log$k -movflags +faststart -f mov $out
done
done
ls -lh media/*.mov
