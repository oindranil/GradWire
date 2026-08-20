python main.py --dataset bail --model appnp --algo hard --loss DFL --lr_ce 0.01 --gamma_ce 0.99 --weight_decay_ce 0.0001 --hidden 64 --dropout 0.25 --tau 100 --lambda_fair 3.0 --n2p 2 --epochs 500 --rewire_ratio 0.01 --rewire_warmup 200 --K 1 --alpha 0.7 --runs 5

python main.py --dataset bail --model gcn --algo hard --loss DFL --lr_ce 0.01 --gamma_ce 0.99 --weight_decay_ce 0.0001 --hidden 32 --dropout 0.5 --tau 100 --lambda_fair 0.5 --rewire_ratio 0.01 --rewire_warmup 200 --epochs 2500 --n2p 2 --runs 5

python main.py --dataset bail --model sage --algo hard --loss DFL --lr_ce 0.01 --gamma_ce 0.99 --weight_decay_ce 0.00001 --hidden 32 --dropout 0.5 --tau 25 --lambda_fair 10.0 --n2p 2 --epochs 500 --rewire_ratio 0.02 --rewire_warmup 200 --runs 5

python main.py --dataset credit --model appnp --algo hard --loss DFL --lr_ce 0.001 --gamma_ce 0.99 --weight_decay_ce 0.0 --hidden 32 --dropout 0.5 --tau 10 --lambda_fair 1.0 --n2p 2 --epochs 500 --rewire_ratio 0.002 --rewire_warmup 200 --K 1 --alpha 0.5 --runs 5

python main.py --dataset credit --model gcn --algo hard --loss DFL --lr_ce 0.005 --gamma_ce 0.99 --weight_decay_ce 0.0005 --hidden 32 --dropout 0.5 --tau 50 --lambda_fair 0.2 --rewire_ratio 0.01 --rewire_warmup 200 --epochs 1000 --n2p 2 --runs 5

python main.py --dataset credit --model sage --algo hard --loss DFL --lr_ce 0.01 --gamma_ce 0.99 --weight_decay_ce 0.0 --hidden 32 --dropout 0.5 --tau 10 --lambda_fair 0.5 --rewire_ratio 0.001 --rewire_warmup 200 --epochs 1000 --n2p 2 --runs 5

python main.py --dataset german --model appnp --algo hard --loss DFL --lr_ce 0.01 --gamma_ce 0.99 --weight_decay_ce 0.0001 --hidden 32 --dropout 0.5 --tau 50 --lambda_fair 0.33 --n2p 2 --epochs 500 --rewire_ratio 0.001 --rewire_warmup 200 --K 1 --alpha 0.5 --runs 5

python main.py --dataset german --model gcn --algo hard --loss DFL --lr_ce 0.001 --gamma_ce 0.995 --weight_decay_ce 0.0 --hidden 32 --dropout 0.5 --tau 25 --lambda_fair 0.05 --rewire_ratio 0.001 --rewire_warmup 250 --epochs 2000 --n2p 2 --runs 5

python main.py --dataset german --model sage --algo hard --loss DFL --lr_ce 0.003 --gamma_ce 0.99 --weight_decay_ce 0.0001 --hidden 32 --dropout 0.6 --tau 25 --lambda_fair 5.0 --n2p 2 --epochs 500 --rewire_ratio 0.01 --rewire_warmup 250 --runs 5

