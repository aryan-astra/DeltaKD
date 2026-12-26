"""Download pinned release files and validate the historical archive."""
from pathlib import Path
import csv
import zipfile
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from items import sha,save

ROOT=Path('run')
HISTORY=Path('../previous.zip')
ARCHIVE='f2ce7fa9657d5c29f63f237da4e41e9c2760b394901bb1a23bb4e51cf1a097ec'
SOURCES={
 'qqp':('nyu-mll/glue','bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c','qqp/{}_s.parquet'),
 'paws':('google-research-datasets/paws','161ece9501cf0a11f3e48bd356eaa82de46d6a09','labeled_final/{}_s.parquet'),
 'redis':('redis/llm-paraphrases','60bf6ea0f579dc32564f2f999aa3c432e9effdf2','data/{}_s.parquet'),
 'parade':('tasksource/parade','466978f31aebf4d052287f32ea3ae393f178f386','PARADE_test.tsv')
}


def fetch(group,split):
    repo,rev,mask=SOURCES[group]
    part='validation' if group=='qqp' and split=='test' else split
    suffix='-00000-of-00003' if group=='redis' and split=='train' else '-00000-of-00001'
    name=mask.format(part).replace('_s.',suffix+'.')
    path=hf_hub_download(repo,name,revision=rev,repo_type='dataset')
    return Path(path)


def main():
    ROOT.mkdir(exist_ok=True)
    assert sha(HISTORY)==ARCHIVE
    assert sha('projection.npz')=='b2a78615fcb8de017d1eb03c052e158d30eec83809b9371ea8f5c25537875885'
    with zipfile.ZipFile(HISTORY) as z:
        print('Previous JSON',[s for s in z.namelist() if s.startswith('results/') and s.endswith('.json') and s.count('/')==1])
    files={}
    for key in SOURCES:
        for split in (['test'] if key=='parade' else ['test','train']):
            path=fetch(key,split)
            files[key+'/'+split]=dict(digest=sha(path),name=path.name)
            if key=='parade':
                with path.open() as f:
                    rows=list(csv.DictReader(f,delimiter='\t'))
                print(len(rows),list(rows[0]), [str(v)[:18] for v in rows[0].values()])
            else:
                tab=pq.ParquetFile(path)
                print(key,split,tab.metadata.num_rows,tab.schema.names)
    save(ROOT/'sources.json',dict(files=files,releases=SOURCES,archive=ARCHIVE))


if __name__=='__main__':
    main()
