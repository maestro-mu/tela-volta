source source/docs/volta/ref2va/evidence/phase-3b.3-6/env.sh
e=source/docs/volta/ref2va/evidence/phase-3b.3-7
knots=1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0
IFS= read -r -d '' prompt < "$f/prompt.txt" || :
common=(render --checkpoint "$checkpoint" --models "$models" --sampler lcm --knots "$knots" --cfg 1 --shift 12/3
        --spark off --reuse off --audio generate --lora none --quant dit=int8 --quant text=int8
        --quant vae-video-dec=fp16 --cuda-graph off --encode-cache off)
ref=(--prompt "$prompt" --ref "$f/reference.png:320x192" --seed 703033)
short=(--size 320x192 --frames 22)
full=(--size 640x1152 --frames 141)
toy=(--prompt "@$PWD/source/native/tests/fixtures/volta_t2va.txt" --seed 702026)
