bash train_pair.sh /bucket/YamadaU/asarkar/DOMINO/dataset/ runs/pilot-accum2 \
  --loader /work/YamadaU/asarkar/Agent2Vec/domino_action_dataloader.py \
  --source zip \
  --batch 2 \
  --grad-accum 2 \
  --steps 5000