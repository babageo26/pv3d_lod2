@echo off
cd /d D:\pv3d\lod2_vlm_pipeline\data\runs\full_ortho_merged_v2
C:\Users\user\anaconda3\envs\lod2_vlm\python.exe -m http.server 8765 --bind 127.0.0.1
