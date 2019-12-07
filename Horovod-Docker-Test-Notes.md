## Build Image
```
$ mkdir horovod-docker
$ wget -O horovod-docker/Dockerfile https://raw.githubusercontent.com/horovod/horovod/master/Dockerfile.gpu
$ # Customize the Dockerfile if needed, e.g. EXPOSE 22 & EXPOSE 40000.
$ # I haven't tested running on multiple machines without the port exposing.
$ docker build -t horovod:latest horovod-docker
```
## Run on Single Machine
```
$ sudo docker run -it --gpus all horovod:latest
root@Gyes:/examples# horovodrun -np 4 -H localhost:4 python pytorch_mnist.py
```
The equivalent mpirun command is:
```
root@Gyes:/examples# mpirun --allow-run-as-root -np 4 \
    -bind-to none -map-by slot -x NCCL_DEBUG=INFO -x LD_LIBRARY_PATH -x PATH \
    -mca pml ob1 -mca btl ^openib python pytorch_mnist.py
```

## Run on Multiple Machines
Assuming labb is the master and labg is the slave (it will also work vice versa), first check the ssh config in shared directory that will be mounted into the container later is correct:
```
kun@Gyes:~$ sudo cat /mnt/share/ssh/config
Host labb
    HostName 128.97.19.162
    User root
    IdentityFile ~/.ssh/id_rsa
    IdentitiesOnly yes
    PubkeyAuthentication yes
```
```
kun@Briareus:~$ sudo cat /mnt/share/ssh/config
Host labg
    HostName 128.97.19.139
    User root
    IdentityFile ~/.ssh/id_rsa
    IdentitiesOnly yes
    PubkeyAuthentication yes
```
**Note:**
User needs to be root instead of kun because it is the container that needs to be ssh'ed into rather than the host.

In labg(slave), run the container and start ssh service in port 40000:
```
$ sudo docker run -it --gpus all --network=host -v /mnt/share/ssh:/root/.ssh horovod:latest
root@Gyes:/examples# bash -c "/usr/sbin/sshd -p 40000; sleep infinity;"
```

**A note on using host network:**
Doing so will lose the network isolation between the container and the host. As a result, opening ssh service on port 40000 should make the container accessible by directly ssh'ing the host at port 40000.

In labb(master), run the container and first check if from master container we can ssh into the slave container:
```
$ sudo docker run -it --gpus all --network=host -v /mnt/share/ssh:/root/.ssh horovod:latest
root@Briareus:/examples# ssh -p 40000 labg date
```
Then start the example:
```
root@Briareus:/examples# horovodrun -np 4 -H labg:4 -p 40000 python pytorch_mnist.py
```
The equivalent mpirun command is:
```
root@Briareus:/examples# mpirun --allow-run-as-root -np 4 -H labg:4 \
    -bind-to none -map-by slot -mca plm_rsh_args "-p 40000" \
    -x NCCL_DEBUG=INFO -x LD_LIBRARY_PATH -x PATH \
    -mca pml ob1 -mca btl ^openib python pytorch_mnist.py
```
To use both master and slave as workers:
```
root@Briareus:/examples# horovodrun -np 8 -H labg:4,localhost:4 -p 40000 python pytorch_mnist.py
```
or equivalent mpirun command (pay attention to the common network interface enp180s0f0):
```bash
root@Briareus:/examples# mpirun --allow-run-as-root -np 8 -H labg:4,localhost:4 \
       -bind-to none -map-by slot -mca plm_rsh_args "-p 40000" \
       -x NCCL_DEBUG=INFO -x LD_LIBRARY_PATH -x PATH -mca pml ob1 \
       -mca btl ^openib -mca btl_tcp_if_include enp180s0f0 \
       python pytorch_mnist.py
```