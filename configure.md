# 配置服务器下载源
打开配置文件：
`sudo cp /etc/apt/sources.list /etc/apt/sources.list.bat`
`sudo vim /etc/apt/sources.list`

写入：
```[bash]
deb <http://mirrors.aliyun.com/ubuntu/> bionic main restricted universe multiverse
deb-src <http://mirrors.aliyun.com/ubuntu/> bionic main restricted universe multiverse
deb <http://mirrors.aliyun.com/ubuntu/> bionic-security main restricted universe multiverse
deb-src <http://mirrors.aliyun.com/ubuntu/> bionic-security main restricted universe multiverse
deb <http://mirrors.aliyun.com/ubuntu/> bionic-updates main restricted universe multiverse
deb-src <http://mirrors.aliyun.com/ubuntu/> bionic-updates main restricted universe multiverse
deb <http://mirrors.aliyun.com/ubuntu/> bionic-backports main restricted universe multiverse
deb-src <http://mirrors.aliyun.com/ubuntu/> bionic-backports main restricted universe multiverse
deb <http://mirrors.aliyun.com/ubuntu/> bionic-proposed main restricted universe multiverse
deb-src <http://mirrors.aliyun.com/ubuntu/> bionic-proposed main restricted universe multiverse
```

更新：
`sudo apt-get update`

## 挂载NFS
### 安装NFS服务
`sudo apt install nfs-common cifs-utils`
###
打开配置文件：`sudo vim /etc/fstab`

在后面加上
```
10.176.64.125:/share/PAMI                    /mnt/pami14       nfs     defaults        0       0
10.176.64.127:/share/PAMI                    /mnt/pami23       nfs     defaults        0       0
10.176.64.126:/share/PAMI                    /mnt/pami26       nfs     defaults        0       0
/dev/sda1     /mnt/local1_ssd    ext4     defaults       0 0
10.176.64.201:/share/PAMI                    /mnt/pami201       nfs     defaults        0       0
10.176.64.202:/share/PAMI                    /mnt/pami202       nfs     defaults        0       0
```
挂载: `sudo mount -a`

# 安装通用环境
## oh-my-zsh
```
sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)"
```

## Anaconda

`https://repo.anaconda.com/archive/Anaconda3-2025.12-1-Linux-x86_64.sh`

## 源

重置源
`conda config --remove-key channels`

清华源
```[bash]
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/msys2/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/bioconda/
conda config --set show_channel_urls yes
```

###

## 系统变量
torch.utils.data.dataloader相关
```[bash]
export NUMEXPR_MAX_THREADS=128
```


# 配置开发环境
## 音频相关
```
pip install librosa
```

## 通用
```
pip install seaborn
pip install torchvision
pip install lightning
```

```
pip install flow_matching
pip install descript-audio-codec
pip install flash-linear-attention
pip install flash-attn --no-build-isolation
```

```
pip install transformers
pip install datasets
```

## 个人
### deepaudio
查看第三方库的位置
```
import site
print(site.getsitepackages())
```

把deepaudio的工作目录放到第三方库里，不然jupyter可能会无法识别
```[bash]
cd /home/zhuyin/anaconda3/lib/python3.13/site-packages
vim deepaudio.pth
... /home/zhuyin
```

把deepaudio的工作目录放到环境变量，不然无法import
```[bash]
export PYTHONPATH="/home/zhuyin"
```

### huggingface
使用huggingface镜像
```[bash]
export HF_ENDPOINT="https://hf-mirror.com"
```