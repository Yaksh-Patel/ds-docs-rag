#!/bin/sh
# Fetch the documentation folders the corpus is built from, at fixed versions, into raw/.
# You only need this to rebuild the files in corpus/, which are already in the repo.
set -e
mkdir -p raw && cd raw
get() { # repo tag folder path licence
  [ -d "$3" ] || git clone -q --depth 1 --branch "$2" --filter=blob:none --sparse "https://github.com/$1.git" "$3"
  git -C "$3" sparse-checkout set --no-cone "$4" "$5"
}
get scikit-learn/scikit-learn 1.10.0 skl '/doc/**' '/COPYING'
get microsoft/LightGBM v4.7.0 lgb '/docs/**' '/LICENSE'
get mlflow/mlflow v3.19.0 mlf '/docs/docs/**' '/LICENSE.txt'
[ -d atlas ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/Yaksh-Patel/ml-guide.git atlas
git -C atlas sparse-checkout set --no-cone '/topics/**'
[ -d site ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/Yaksh-Patel/Yaksh-Patel.github.io.git site
git -C site sparse-checkout set --no-cone '/_posts/**'
mkdir -p posts && cp site/_posts/*ds-pipeline-*.md posts/
