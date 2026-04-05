import pandas as pd
import numpy as np
import xml.etree.ElementTree as ET

print("Đang đọc dữ liệu...")
df = pd.read_csv('raw_data.csv')
tree = ET.parse('annotations.xml')
root = tree.getroot()

width = float(root.find('.//original_size/width').text)
height = float(root.find('.//original_size/height').text)

cvat_data = []
for track in root.findall('.//track'):
    if track.get('label') == 'hand': #chuẩn hóa tên nhãn
        for pts in track.findall('points'):
            if pts.get('outside') == '1': continue
            frame = int(pts.get('frame'))
            coords = pts.get('points').split(',')
            
            x = float(coords[0]) / width  
            y = float(coords[1]) / height 
            cvat_data.append({'frame': frame, 'X_cvat': x, 'Y_cvat': y})

df_cvat = pd.DataFrame(cvat_data)

print("Đang tiến hành dung hợp (Fusion) và nội suy (Interpolation) Z...")
if not df_cvat.empty:
    df = df.merge(df_cvat, on='frame', how='left')
    df['X'] = np.where(df['X_cvat'].notna(), df['X_cvat'], df['X'])
    df['Y'] = np.where(df['Y_cvat'].notna(), df['Y_cvat'], df['Y'])
    df['Z'] = np.where(df['X_cvat'].notna(), np.nan, df['Z'])
    df.drop(columns=['X_cvat', 'Y_cvat'], inplace=True)

df['Z'] = df['Z'].interpolate(method='linear')

df.to_csv('clean_data.csv', index=False)
print("=> HOÀN TẤT! Dữ liệu clean_data.csv 3 chiều đã sẵn sàng!")