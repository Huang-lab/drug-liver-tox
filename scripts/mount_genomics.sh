if ! mountpoint -q ~/v9_data/genomics; then
  echo "yea"
  mkdir -p ~/v9_data/genomics
  gcsfuse --implicit-dirs --only-dir v9 --billing-project "$GOOGLE_CLOUD_PROJECT" -o ro vwb-aou-datasets-controlled ~/v9_data/genomics
fi