from pathlib import Path
import sys
import pandas as pd
import numpy as np
import sklearn
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, confusion_matrix
import joblib

base = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
file = base / 'du_lieu_rac_thai_chung.csv'
out = base / 'ket_qua'
out.mkdir(exist_ok=True)
df = pd.read_csv(file)
features = ['Vat_lieu_chinh', 'Khoi_luong_g', 'Tinh_trang', 'Muc_do_ban']
labels = sorted(df['Nhom_chat_thai'].unique())
short = ['Nhóm 1', 'Nhóm 2', 'Nhóm 3']
assert df.shape == (150, 8) and df['Ma_mau'].is_unique and df['Nhom_chat_thai'].value_counts().eq(50).all() and len(labels)==3
X, y = df[features], df['Nhom_chat_thai']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pre = ColumnTransformer([('num', SimpleImputer(strategy='median'), ['Khoi_luong_g']), ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), ['Vat_lieu_chinh', 'Tinh_trang', 'Muc_do_ban'])])
model = Pipeline([('pre', pre), ('tree', DecisionTreeClassifier(criterion='gini', max_depth=4, min_samples_split=15, min_samples_leaf=8, random_state=42))])
cv = cross_val_score(model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='accuracy')
model.fit(X_train, y_train)
pred = model.predict(X_test)
train_acc = model.score(X_train, y_train)
test_acc = accuracy_score(y_test, pred)
report = classification_report(y_test, pred, labels=labels, target_names=short, output_dict=True, zero_division=0)
cm = confusion_matrix(y_test, pred, labels=labels)
result = df.loc[X_test.index, ['Ma_mau','Ten_vat_the']+features+['Nhom_chat_thai']].copy()
result['Du_doan'] = pred
result['Dung'] = result['Nhom_chat_thai'].eq(result['Du_doan'])
result.to_csv(out/'du_doan_test.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(report).T.to_csv(out/'chi_so.csv', encoding='utf-8-sig')
pd.DataFrame(cm,index=short,columns=short).to_csv(out/'ma_tran_nham_lan.csv',encoding='utf-8-sig')
pd.DataFrame({'Ma_mau':df['Ma_mau'],'Tap':np.where(df.index.isin(X_train.index),'Train','Test')}).to_csv(out/'phan_chia.csv',index=False,encoding='utf-8-sig')
tree = model.named_steps['tree']
names = model.named_steps['pre'].get_feature_names_out()
readable = [n.replace('cat__','').replace('num__','').replace('Vat_lieu_chinh_','Vật liệu: ').replace('Tinh_trang_','Tình trạng: ').replace('Muc_do_ban_','Mức bẩn: ').replace('Khoi_luong_g','Khối lượng (g)') for n in names]
plt.rcParams['font.family']='DejaVu Sans'
fig, ax = plt.subplots(figsize=(12,5)); plot_tree(tree,feature_names=readable,class_names=short,filled=True,rounded=True,precision=2,fontsize=9,ax=ax); fig.tight_layout(); fig.savefig(out/'cay_quyet_dinh.png',dpi=240,bbox_inches='tight'); plt.close(fig)
fig, ax = plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(cm,display_labels=short).plot(ax=ax,cmap='Blues',colorbar=False); ax.set_xlabel('Nhãn dự đoán'); ax.set_ylabel('Nhãn thực tế'); fig.tight_layout(); fig.savefig(out/'ma_tran.png',dpi=240); plt.close(fig)
fig, ax = plt.subplots(figsize=(7,3.2)); pd.DataFrame(report).T.loc[short,['precision','recall','f1-score']].mul(100).plot.bar(ax=ax,rot=0); ax.set_ylabel('Tỷ lệ (%)'); ax.set_ylim(0,110); ax.legend(['Precision','Recall','F1-score'],loc='lower right'); fig.tight_layout(); fig.savefig(out/'chi_so.png',dpi=240); plt.close(fig)
joblib.dump(model,out/'decision_tree.joblib')
print('Versions:',sys.version.split()[0],pd.__version__,np.__version__,sklearn.__version__,matplotlib.__version__)
print('Missing:',df.isna().sum().to_dict()); print('Train/Test:',len(X_train),len(X_test)); print('CV:',cv,cv.mean(),cv.std()); print('Accuracy:',train_acc,test_acc); print(pd.DataFrame(report).T); print(cm); print('Tree:',tree.get_depth(),tree.tree_.node_count,tree.get_n_leaves()); print(export_text(tree,feature_names=readable)); print('Errors:',result.loc[~result.Dung].to_string(index=False))
