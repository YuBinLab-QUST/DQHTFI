DTI 运行指令汇总
================

说明：
1. 如果 protein_to_pfam_domains.pkl、smiles_to_brics.pkl、smiles_to_brics_atom_map.pkl 已经存在，可以不用重新运行 preprocess.py。
2. 如果 frag_chemberta.pt 和 prot_esm_domain.pt 已经存在，可以不用重新运行 lm_embed.py。
3. 当前新版代码不再依赖 Hard Concrete / L0 / ID bias。
4. 下面命令默认在 DTI 代码目录下执行，例如：cd ~/Documents/DTI

一、DTI 预处理命令
----------------
BindingDB:
python preprocess.py --data bindingdb --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5
python preprocess.py --data celegans --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5

Davis:
python preprocess.py --data davis --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5

KIBA:
python preprocess.py --data kiba --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5

二、DTI 预训练 embedding 提取命令
-------------------------------
BindingDB:
python lm_embed.py --data bindingdb --cfg configs/DTIModel.yaml --batch-size 32 --device cuda:0
python lm_embed.py --data celegans --cfg configs/DTIModel.yaml --batch-size 32

Davis:
python lm_embed.py --data davis --cfg configs/DTIModel.yaml --batch-size 32 --device cuda:0

KIBA:
python lm_embed.py --data kiba --cfg configs/DTIModel.yaml --batch-size 32 --device cuda:0

三、DTI 常规训练命令
------------------
BindingDB:
python main.py --cfg configs/DTIModel.yaml --data bindingdb
python main.py --cfg configs/DTIModel.yaml --data biosnap

Davis:
python main.py --cfg configs/DTIModel.yaml --data davis

KIBA:
python main.py --cfg configs/DTIModel.yaml --data kiba

四、DTI 冷启动训练命令
--------------------
BindingDB:
python cold_start.py --cfg configs/Cold_Start.yaml --data bindingdb
python cold_start.py --cfg configs/Cold_Start.yaml --data human

Davis:
python cold_start.py --cfg configs/Cold_Start.yaml --data davis

KIBA:
python cold_start.py --cfg configs/Cold_Start.yaml --data kiba

五、指定设备运行
---------------
使用 cuda:0:
python main.py --cfg configs/DTIModel.yaml --data bindingdb --device cuda:0

使用 cuda:1:
python main.py --cfg configs/DTIModel.yaml --data bindingdb --device cuda:1

使用 CPU:
python main.py --cfg configs/DTIModel.yaml --data bindingdb --device cpu

六、指定随机种子运行
------------------
BindingDB 常规训练 seed=42:
python main.py --cfg configs/DTIModel.yaml --data bindingdb --seed 42

BindingDB 冷启动 seed=42:
python cold_start.py --cfg configs/Cold_Start.yaml --data bindingdb --seed 42
