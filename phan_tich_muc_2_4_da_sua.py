from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
base = Path(__file__).resolve().parent
out = base / 'charts'
out.mkdir(exist_ok=True)
df = pd.read_csv(base / 'du_lieu_rac_thai_chung.csv')
assert df.shape == (150, 8) and df.Ma_mau.is_unique
assert df.duplicated().sum() == 0
order = ['Nhóm 1', 'Nhóm 2', 'Nhóm 3']
df['Nhom'] = df.Nhom_chat_thai.str.extract(r'^(Nhóm [123])', expand=False)
assert df.Nhom.value_counts().reindex(order).tolist() == [50,50,50]
assert df.isna().sum().sum() == 6
print('Dữ liệu thiếu:\n', df.isna().sum())
counts = df.Nhom.value_counts().reindex(order)
print('Số mẫu:\n', counts)
vl = pd.crosstab(df.Vat_lieu_chinh.fillna('Chưa ghi nhận'), df.Nhom).reindex(columns=order, fill_value=0)
print('Vật liệu:\n', vl)
for col in ['Tinh_trang','Muc_do_ban','Kha_nang_tai_che','Ten_vat_the']:
    print(col, '\n', pd.crosstab(df[col].fillna('Chưa ghi nhận'), df.Nhom).reindex(columns=order, fill_value=0))
print(df.groupby('Nhom').Khoi_luong_g.describe().round(2))
print('Chung:\n', df.Khoi_luong_g.describe().round(2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
def save(name):
    plt.tight_layout(); plt.savefig(out/name,dpi=240,bbox_inches='tight'); plt.close()
ax=counts.plot.bar(figsize=(6.3,2.3),rot=0); ax.bar_label(ax.containers[0]); ax.set_ylim(0,60); ax.set_ylabel('Số mẫu'); ax.set_xlabel(''); save('hinh_2_2.png')
ax=vl.drop(index='Chưa ghi nhận',errors='ignore').plot.barh(stacked=True,figsize=(6.3,3.1)); ax.set_xlabel('Số mẫu có thông tin'); ax.set_ylabel(''); ax.legend(title=''); save('hinh_2_3.png')
for col, labels, name in [('Tinh_trang',['Khô','Ẩm','Ướt'],'hinh_2_4.png'),('Muc_do_ban',['Sạch','Bẩn nhẹ','Bẩn'],'hinh_2_5.png')]:
    tab=pd.crosstab(df.Nhom,df[col]).reindex(index=order,columns=labels,fill_value=0)
    ax=tab.plot.bar(figsize=(6.3,2.3),rot=0); ax.set_ylabel('Số mẫu'); ax.set_xlabel(''); ax.legend(title=''); save(name)
plt.figure(figsize=(6.3,2.8)); plt.boxplot([df.loc[df.Nhom==n,'Khoi_luong_g'].dropna() for n in order]); plt.xticks([1,2,3],order); plt.ylabel('Khối lượng (g)'); save('hinh_2_6.png')
