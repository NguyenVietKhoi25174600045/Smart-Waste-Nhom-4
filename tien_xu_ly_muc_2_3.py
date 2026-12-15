from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent
RAW = BASE / 'du_lieu_phan_loai_rac_3_nhom.csv'
CLEAN = BASE / 'du_lieu_rac_thai_chung.csv'
FEATURES = ['Vat_lieu_chinh', 'Khoi_luong_g', 'Tinh_trang', 'Muc_do_ban']
TARGET = 'Nhom_chat_thai'
MATERIAL = {'Chai nhựa':'Nhựa','Hộp nhựa':'Nhựa','Chai thủy tinh':'Thủy tinh', 'Giấy báo':'Giấy','Giấy carton':'Giấy','Lon kim loại':'Kim loại','Gốm sứ vỡ':'Gốm sứ','Khăn giấy bẩn':'Giấy','Bụi và rác quét nhà':'Hỗn hợp','Tã/bỉm':'Hỗn hợp','Vật liệu hỗn hợp khó tái chế':'Hỗn hợp'}

def prepare():
    raw = pd.read_csv(RAW)
    df = raw.drop_duplicates().copy()
    assert df.Ma_mau.is_unique and df[TARGET].notna().all()
    expected = df.Ten_vat_the.map(MATERIAL)
    change = expected.notna() & df.Vat_lieu_chinh.notna() & df.Vat_lieu_chinh.ne(expected)
    audit = df.loc[change, ['Ma_mau','Ten_vat_the','Vat_lieu_chinh']].copy()
    audit['Vat_lieu_sau'] = expected[change]
    audit = audit.rename(columns={'Vat_lieu_chinh':'Vat_lieu_truoc'})
    df.loc[change,'Vat_lieu_chinh'] = expected[change]
    df.to_csv(CLEAN,index=False,encoding='utf-8-sig')
    audit.to_csv(BASE/'nhat_ky_chinh_sua_vat_lieu.csv',index=False,encoding='utf-8-sig')
    print('Goc:', raw.shape, '| Sau loai trung:',df.shape)
    print('So dong sua vat lieu:',len(audit))
    print('O thieu:',df.isna().sum().to_dict())
    print(df[TARGET].value_counts().sort_index())
    return df

def make_preprocessor():
    return ColumnTransformer([
        ('number', SimpleImputer(strategy='median'), ['Khoi_luong_g']),
        ('category', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), ['Vat_lieu_chinh','Tinh_trang','Muc_do_ban'])
    ])

if __name__ == '__main__':
    prepare()
