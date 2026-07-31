# cv_source
视觉算法部署代码，详细部署流程见
https://c1jw7i5fp7q.feishu.cn/wiki/H08jwfaOlitU6ckSuOCc0zoCnb1


## Directory Structure
```
cv_source/
├── build/
├── devel/
├── jetson_runtime_libs/                                             # docker容器需要的.so文件
├── src/                                                             # 视觉代码
├── cusparselt-local-tegra-repo-ubuntu2204-0.8.1_0.8.1-1_arm64.deb   # 如果宿主机未安装此包，需自行安装
├── start_services.sh                                                # 视觉服务自启的脚本
```
## 部署流程
- cuSPARSELt安装指令（如果宿主机已安装，忽略这步）
```
sudo dpkg -i cusparselt-local-tegra-repo-ubuntu2204-0.8.1_0.8.1-1_arm64.deb
sudo cp /var/cusparselt-local-tegra-repo-ubuntu2204-0.8.1/cusparselt-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cusparselt
```

- load镜像tar包

```
docker load -i cv_jetpack6.tar
```

- 启容器方式
```
docker run -d \
  --name naviai_seg_pose_auto \
  --restart=always \
  --privileged \
  --runtime=nvidia \
  --network host \
  --shm-size 32g \
  -e DISPLAY=$DISPLAY \
  -e LD_PRELOAD=/opt/conda/envs/LearningNav/lib/libstdc++.so.6 \
  -e LD_LIBRARY_PATH=/home/Planner_ws/.ros_runtime/usr/lib/aarch64-linux-gnu:/opt/conda/envs/LearningNav/lib:/usr/lib/aarch64-linux-gnu/openblas-pthread:/usr/lib/aarch64-linux-gnu/libcusparseLt/12:/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:$LD_LIBRARY_PATH \
  -v /dev:/dev \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /home/naviai/cv_source:/home/Planner_ws \
  -v /home/naviai/cv_source/jetson_runtime_libs:/home/Planner_ws/.ros_runtime/usr/lib/aarch64-linux-gnu:ro \
  -v /usr/local/cuda:/usr/local/cuda:ro \
  --entrypoint /home/Planner_ws/start_services.sh \
  naviai_seg_pose_auto:autostart
  ```
  - 视觉服务自启

  查看分割和位姿估计服务是否自启成功：
  ```
  docker logs -f naviai_seg_pose_auto
  ```
- 服务调用

调用分割action和位姿服务：
```
docker exec -it naviai_seg_pose_auto bash
source /home/Planner_ws/devel/setup.bash
cd /home/Planner_ws/src/naviai_manip_instance_segmentation/scripts/seg_action
python seg_pose_action_client.py
```