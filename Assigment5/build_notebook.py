import json
from pathlib import Path

cells = []
def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.splitlines(True)))
def code(s):
    cells.append(dict(cell_type="code", metadata={}, source=s.splitlines(True), outputs=[], execution_count=None))

md("""# Arabic aspect-based sentiment analysis
Individual sparse-text classification experiment. Set your name and data path, then run all cells. Competition data stays local. No unlabeled data is used.""")
code(r"""from pathlib import Path
import json, re, unicodedata, platform, os
from collections import Counter
import numpy as np
import pandas as pd
import sklearn, joblib, scipy
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, precision_score, recall_score

FULL_NAME = "Abdalrahman_Maher"  # Confirm this matches your committee registration.
OUT = Path.cwd().resolve()
# The official competition files belong in mlearn/data.
project = next((p for p in [OUT, *OUT.parents] if p.name.lower() == 'mlearn'), None)
candidates = []
if os.environ.get('ABSA_DATA_DIR'):
    candidates.append(Path(os.environ['ABSA_DATA_DIR']).expanduser())
if project is not None:
    candidates.append(project/'data')
candidates.extend([OUT/'data', OUT])
def is_absa_data(p):
    import csv
    try:
        with (p/'train.csv').open(encoding='utf-8-sig', newline='') as f:
            header = set(next(csv.reader(f)))
        return {'review_id','review_text','aspect_sentiments','platform','business_category'} <= header and (p/'test.csv').is_file()
    except (OSError, StopIteration, UnicodeError):
        return False
DATA = next((p for p in candidates if is_absa_data(p)), None)
if DATA is None:
    raise FileNotFoundError("Official Arabic ABSA train.csv and test.csv not found. Run download_data.py or set ABSA_DATA_DIR to mlearn/data.")
print("Data", DATA, "Output", OUT)
train = pd.read_csv(DATA/'train.csv')
texts = train.review_text.fillna('').astype(str)
ASPECTS = ['service','food','app_experience','ambiance','price','cleanliness','delivery','general','none']
SENTS = ['positive','negative','neutral']
LABELS = [a+'|'+s for a in ASPECTS for s in SENTS if a != 'none' or s == 'neutral']
ys = train.aspect_sentiments.map(lambda v: [a+'|'+s for a,s in json.loads(v).items()])
assert all(set(y) <= set(LABELS) for y in ys)
mlb = MultiLabelBinarizer(classes=LABELS)
Y = mlb.fit_transform(ys)
pairs = Counter(p for y in ys for p in y)
display(train.head(3))""")
md("""## 1. Data analysis
Count labels, review lengths and the distribution across platforms and business categories. Group rates show the fraction of reviews mentioning each aspect.""")
code(r"""display(pd.Series({a:sum(n for p,n in pairs.items() if p.startswith(a+'|')) for a in ASPECTS}, name='aspect count'))
display(pd.Series({s:sum(n for p,n in pairs.items() if p.endswith('|'+s)) for s in SENTS}, name='sentiment count'))
display(ys.map(len).value_counts().sort_index().rename('reviews'))
display(pd.Series({p:pairs[p] for p in LABELS}, name='pair count').sort_values())
display(texts.str.len().describe())
for col in ['platform','business_category']:
    display(train[col].value_counts())
    rows = []
    for val, ix in train.groupby(col).groups.items():
        counts = Counter(p.split('|')[0] for i in ix for p in ys.iloc[i])
        rows.append(dict(group=val, reviews=len(ix), **{a:round(counts[a]/len(ix),3) for a in ASPECTS}))
    display(pd.DataFrame(rows).sort_values('reviews',ascending=False))""")
md("""## 2. Edge cases
These overlapping heuristics count candidate examples. Elongation is a proxy for spelling variation, not a dialect label. Inspect examples locally.""")
code(r"""arabic = re.compile(r'[\u0600-\u06FF]')
latin = re.compile('[A-Za-z]')
flags = {
 'one word': texts.str.split().str.len().eq(1),
 'repeated': texts.duplicated(keep=False),
 'mixed language': texts.map(lambda t: bool(arabic.search(t) and latin.search(t))),
 'no Arabic script': texts.map(lambda t: not bool(arabic.search(t))),
 'emoji-heavy proxy': texts.map(lambda t: sum(unicodedata.category(c)=='So' for c in t)>=2),
 'elongation': texts.str.contains(r'(.)\1{2,}',regex=True),
 'mixed sentiment': ys.map(lambda y: any(p.endswith('|positive') for p in y) and any(p.endswith('|negative') for p in y)),
 'none': ys.map(lambda y: 'none|neutral' in y)
}
for name, mask in flags.items():
    print(name, int(mask.sum()))
    display(train.loc[mask,['review_text','aspect_sentiments']].head(2))""")
md("""## 3. Preprocessing and validation split
Normalize Unicode, remove diacritics and tatweel, normalize alef and whitespace. Keep negation, punctuation and emoji. Split unique normalized texts to keep duplicates together. Fit features only on the training split.""")
code(r"""def clean(t):
    t = unicodedata.normalize('NFKC', str(t))
    t = re.sub(r'[\u064B-\u065F\u0670\u0640]', '', t)
    t = re.sub('[أإآٱ]', 'ا', t)
    return re.sub(r'\s+', ' ', t).strip().lower()
cleaned = texts.map(clean)
gtr, gva = train_test_split(cleaned.unique(), test_size=.2, random_state=42)
itr = np.flatnonzero(cleaned.isin(gtr))
iva = np.flatnonzero(cleaned.isin(gva))
print('Training',len(itr),'Validation',len(iva))""")
md("""## 4. Compare methods
Compare word TF-IDF with word and character TF-IDF. Train one binary logistic classifier per aspect-sentiment pair. Tune a global threshold on validation micro-F1. Decode at most one sentiment per aspect and require at least one pair.""")
code(r"""def features(kind):
    word = TfidfVectorizer(ngram_range=(1,2), token_pattern=r'(?u)\b\w+\b', sublinear_tf=True)
    if kind == 'word':
        return word
    return FeatureUnion([('word',word), ('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True))])
def fit_model(kind, x, y):
    vec = features(kind)
    X = vec.fit_transform(x)
    clf = OneVsRestClassifier(LogisticRegression(C=4,max_iter=1000,solver='liblinear'))
    clf.fit(X,y)
    return vec,clf
def decode(probs, threshold):
    result = np.zeros_like(probs,dtype=int)
    for i,row in enumerate(probs):
        for a in ASPECTS:
            inds = [j for j,p in enumerate(LABELS) if p.startswith(a+'|')]
            j = inds[int(np.argmax(row[inds]))]
            if row[j] >= threshold:
                result[i,j] = 1
        if not result[i].any():
            result[i,int(np.argmax(row))] = 1
    return result
experiments = []
best = None
for kind in ['word','word_char']:
    vec,clf = fit_model(kind,cleaned.iloc[itr],Y[itr])
    probs = clf.predict_proba(vec.transform(cleaned.iloc[iva]))
    score, threshold = max((f1_score(Y[iva],decode(probs,t),average='micro',zero_division=0),t) for t in np.arange(.1,.61,.05))
    row = dict(method=kind, micro_f1=score, threshold=threshold)
    experiments.append(row)
    if best is None or score > best['micro_f1']:
        best = row
        best_pred = decode(probs,threshold)
display(pd.DataFrame(experiments))
print('Selected',best)""")
md("""## 5. Evaluation
The validation set also selects the model and threshold, so the score may be optimistic. A pair is correct only when both aspect and sentiment match. Review errors locally and consider why they occurred.""")
code(r"""for metric in [precision_score,recall_score,f1_score]:
    print(metric.__name__,metric(Y[iva],best_pred,average='micro',zero_division=0))
per = []
for a in ASPECTS:
    ix = [j for j,p in enumerate(LABELS) if p.startswith(a+'|')]
    per.append(dict(aspect=a, support=int(Y[iva][:,ix].sum()), f1=f1_score(Y[iva][:,ix],best_pred[:,ix],average='micro',zero_division=0)))
display(pd.DataFrame(per))
def unpack(row):
    return dict(p.split('|') for p,bit in zip(LABELS,row) if bit)
errors = np.flatnonzero((Y[iva] != best_pred).any(axis=1))
error_rows = [dict(text=texts.iloc[iva[k]], truth=unpack(Y[iva[k]]), prediction=unpack(best_pred[k])) for k in errors[:3]]
display(pd.DataFrame(error_rows))""")
md("""## 6. Final training and inference
Refit on all labeled data. Save the vectorizer, classifiers and threshold. Test text is used only for final inference.""")
code(r"""vec,clf = fit_model(best['method'],cleaned,Y)
bundle = dict(vectorizer=vec,classifier=clf,labels=LABELS,threshold=float(best['threshold']))
joblib.dump(bundle,OUT/'absa_model.joblib',compress=3)
def predict_submission(test,bundle):
    assert bundle['labels'] == LABELS
    x = test.review_text.fillna('').astype(str).map(clean)
    p = bundle['classifier'].predict_proba(bundle['vectorizer'].transform(x))
    pred = decode(p,bundle['threshold'])
    return pd.DataFrame(dict(review_id=test.review_id, aspect_sentiments=[json.dumps(unpack(r),ensure_ascii=False) for r in pred]))
test = pd.read_csv(DATA/'test.csv')
saved = joblib.load(OUT/'absa_model.joblib')
submission = predict_submission(test,saved)
assert len(submission)==len(test) and submission.review_id.is_unique
submission.to_csv(OUT/(FULL_NAME+'_submission.csv'),index=False)
display(submission.head())
versions = f'Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, sklearn {sklearn.__version__}, joblib {joblib.__version__}'
(OUT/'README.txt').write_text('Run on your PC or Kaggle. '+versions+'\nSet FULL_NAME in the first cell. Official CSVs are discovered in mlearn/data, or set ABSA_DATA_DIR. Run all cells from Assigment5. For inference, define the helper functions and constants, load absa_model.joblib with joblib.load, and call predict_submission(test, saved).\n',encoding='utf-8')""")
md("""## 7. Presentation
Generate slides from actual local results. Add the public leaderboard score after submitting and explain the likely causes of the validation errors. No unlabeled data was used.""")
code(r"""from matplotlib.backends.backend_pdf import PdfPages
import textwrap
import arabic_reshaper
from bidi.algorithm import get_display
def display_text(s):
    return get_display(arabic_reshaper.reshape(s)) if re.search(r'[\u0600-\u06FF]',s) else s
def printable_symbols(s):
    # Matplotlib's default PDF font cannot render many emoji.
    return ''.join(f' [U+{ord(c):X}] ' if unicodedata.category(c) in ('So','Sk') else c
                   for c in str(s) if c not in ('\ufe0f','\u200d'))
def slide(pdf,title,lines):
    fig=plt.figure(figsize=(13.33,7.5),facecolor='#f6f8fc')
    fig.text(.06,.88,title,fontsize=24,weight='bold',color='#17345b')
    wrapped=[textwrap.fill(printable_symbols(line),width=105) for line in lines]
    units=sum(s.count('\n')+1.5 for s in wrapped)
    step=min(.065,.64/max(units,1))
    y=.76
    for s in wrapped:
        fig.text(.07,y,'\n'.join(display_text(line) for line in s.split('\n')),fontsize=15,color='#20334d',va='top',parse_math=False)
        y-=step*(s.count('\n')+1.5)
    pdf.savefig(fig)
    plt.close(fig)
with PdfPages(OUT/'Presentation.pdf') as pdf:
    slide(pdf,'Arabic aspect-based sentiment analysis',[FULL_NAME,'Session 5 | Individual project',f'{len(train)} labeled reviews'])
    slide(pdf,'Data analysis',[f'{a}: {sum(n for p,n in pairs.items() if p.startswith(a+"|"))}' for a in ASPECTS])
    slide(pdf,'Text distribution',[f"Mean length: {texts.str.len().mean():.1f} characters",f"Median length: {texts.str.len().median():.1f} characters"]+[f"Platform {k}: {v}" for k,v in train.platform.value_counts().items()]+[f"Category {k}: {v}" for k,v in train.business_category.value_counts().head(5).items()])
    slide(pdf,'Text and edge cases',[f'{k}: {int(v.sum())}' for k,v in flags.items()])
    for name,mask in flags.items():
        slide(pdf,'Examples: '+name,[str(t)[:200] for t in train.loc[mask,'review_text'].head(2)]+['Keep text after normalization.'])
    slide(pdf,'Preprocessing',['Unicode normalization, diacritics and tatweel removal reduce spelling variation.','Normalize alef and whitespace. Keep negation, punctuation and emoji.','Group duplicate texts before splitting.'])
    slide(pdf,'Methods compared',[f"{r['method']}: micro-F1 {r['micro_f1']:.3f}, threshold {r['threshold']:.2f}" for r in experiments]+['Character features can capture spelling variants.'])
    slide(pdf,'Unlabeled data',['Not used. Both experiments use labeled training data only.'])
    slide(pdf,'Final pipeline',['Raw text → normalization → TF-IDF → logistic regression → threshold and aspect constraints → JSON → CSV',f"Selected: {best['method']}"])
    slide(pdf,'Validation results',[f"Micro-F1: {best['micro_f1']:.3f}",'Development score used for model selection. Add actual public leaderboard score after submission.']+[f"{r['aspect']}: {r['f1']:.3f}" for r in per])
    for i,r in enumerate(error_rows):
        missing = sorted(set(r['truth']) - set(r['prediction']))
        extra = sorted(set(r['prediction']) - set(r['truth']))
        flipped = [a for a in r['truth'] if a in r['prediction'] and r['truth'][a] != r['prediction'][a]]
        slide(pdf,f'Validation error {i+1}',[r['text'][:250],f"Truth: {r['truth']}",f"Prediction: {r['prediction']}",f'Missed aspects: {missing}; extra aspects: {extra}; sentiment mismatch: {flipped}.','Possible cause: ambiguous wording or limited examples of the expression. Review the text to assess this.'])
print('Presentation.pdf created')""")
md("""## 8. Submission checklist
Inspect all outputs and slides. Add the real public leaderboard score and your explanations of mistakes. Upload the CSV to Kaggle and select it for final ranking. Place the executed notebook, CSV, model, README and slides in the requested Drive folder. Submit its link on the IEEE website.""")
notebook=dict(cells=cells,metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')},nbformat=4,nbformat_minor=4)
Path(__file__).with_name('Arabic_ABSA.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
