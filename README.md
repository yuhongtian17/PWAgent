# AI for PWA

## Installation Step by Step

Yes indeed, it depends on [tf-pwa](https://github.com/jiangyi15/tf-pwa):

```shell
# ref: https://developer.nvidia.com/cuda-toolkit-archive
wget https://developer.download.nvidia.com/compute/cuda/12.5.1/local_installers/cuda_12.5.1_555.42.06_linux.run
sudo sh cuda_12.5.1_555.42.06_linux.run

# sudo mv /usr/local/cuda-12.5/ /home/inituser/Workspace/envs/
# sudo ln -s /home/inituser/Workspace/envs/cuda-12.5/ /usr/local/

# Add CUDA path
echo "export PATH=/usr/local/cuda-12.5/bin:\$PATH" >> ~/.bashrc
echo "export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:\$LD_LIBRARY_PATH" >> ~/.bashrc
echo "" >> ~/.bashrc
cat ~/.bashrc
source ~/.bashrc
nvcc -V

# NO sudo when install anaconda
wget https://mirror.tuna.tsinghua.edu.cn/anaconda/archive/Anaconda3-2024.10-1-Linux-x86_64.sh
chmod +x ./Anaconda3-2024.10-1-Linux-x86_64.sh
./Anaconda3-2024.10-1-Linux-x86_64.sh

conda create -n pwa312 python=3.12 -y

# mv /opt/conda/envs/pwa312/ /home/inituser/Workspace/envs/
# ln -s /home/inituser/Workspace/envs/pwa312/ /opt/conda/envs/

conda activate pwa312

pip install tensorflow[and-cuda]==2.20.0 --index https://pypi.tuna.tsinghua.edu.cn/simple/
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"

pip install matplotlib pyyaml scipy setuptools_scm sympy uproot nvitop --index https://pypi.tuna.tsinghua.edu.cn/simple/

cd /home/inituser/Workspace/pwa312/
mkdir -p phiss_small/dat/

git clone https://github.com/jiangyi15/tf-pwa.git
cd tf-pwa/
pip install -v -e . --index https://pypi.tuna.tsinghua.edu.cn/simple/
cd ../

git clone https://github.com/yuhongtian17/PWAgent.git
cp -r PWAgent/* ./

cd /home/inituser/Workspace/pwa312/phiss_small/pwa/
nohup bash main_single.sh > nohup_single.log 2>&1 &
nohup bash main_combine.sh > nohup_combine.log 2>&1 &
nohup bash main_pwagent.sh > nohup_pwagent.log 2>&1 &
```

