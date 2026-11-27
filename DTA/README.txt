DTA 运行指令汇总
================

说明：
1. 如果 protein_to_pfam_domains.pkl、smiles_to_brics.pkl、smiles_to_brics_atom_map.pkl 已经存在，可以不用重新运行 preprocess.py。
2. 如果 frag_chemberta.pt 和 prot_esm_domain.pt 已经存在，可以不用重新运行 lm_embed.py。
3. 当前新版代码不再依赖 Hard Concrete / L0 / ID bias。
4. 下面命令默认在 DTA 代码目录下执行，例如：cd ~/Documents/DTA

一、DTA 预处理命令
----------------
Davis:
python preprocess.py --data davis --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5

KIBA:
python preprocess.py --data kiba --hmm-db pfam/Pfam-A.hmm --threads 16 --evalue 1e-5

二、DTA 预训练 embedding 提取命令
-------------------------------
Davis:
python lm_embed.py --data davis --cfg configs/DTIModel.yaml --batch-size 64 --device cuda:0

KIBA:
python lm_embed.py --data kiba --cfg configs/DTIModel.yaml --batch-size 64 --device cuda:0

三、DTA 常规训练命令
------------------
Davis:
python main.py --cfg configs/DTIModel.yaml --data davis

KIBA:
python main.py --cfg configs/DTIModel.yaml --data kiba

四、DTA 冷启动训练命令
--------------------
Davis cold drug:
python cold_start.py --cfg configs/Cold_Start.yaml --data davis --cold_setting cold_drug

Davis cold target:
python cold_start.py --cfg configs/Cold_Start.yaml --data davis --cold_setting cold_target

KIBA cold drug:
python cold_start.py --cfg configs/Cold_Start.yaml --data kiba --cold_setting cold_drug

KIBA cold target:
python cold_start.py --cfg configs/Cold_Start.yaml --data kiba --cold_setting cold_target

五、指定设备运行
---------------
使用 cuda:0:
python main.py --cfg configs/DTIModel.yaml --data davis --device cuda:0

使用 cuda:1:
python main.py --cfg configs/DTIModel.yaml --data davis --device cuda:1

使用 CPU:
python main.py --cfg configs/DTIModel.yaml --data davis --device cpu

六、指定随机种子运行
------------------
Davis 常规训练 seed=42:
python main.py --cfg configs/DTIModel.yaml --data davis --seed 42

Davis cold drug seed=42:
python cold_start.py --cfg configs/Cold_Start.yaml --data davis --cold_setting cold_drug --seed 42

Davis cold target seed=42:
python cold_start.py --cfg configs/Cold_Start.yaml --data davis --cold_setting cold_target --seed 42
