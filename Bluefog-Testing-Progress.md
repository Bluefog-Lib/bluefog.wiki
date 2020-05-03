Bluefog heavily relied on the MPI implementation and the running environment. Because Bluefog aimed to be a universal library, testing on the various environments is critical. We summary the progress here.

The symbol `S(multi)` means it succeeds on multiple machines case. `S(single)` means it succeeds at least on a single machine case (multi-case has not tested yet). `F(xx)` means failed and `xx` is the reason. 

## CPU case (Unix + Mac OS + Docker):
* Pytorch Library

|                       | Open MPI > 4.0| Open MPI < 2.0  | MPICH | Others |
| ----------------------|:-------------:| ---------------:|------:| ------:|
| 3 Collective Ops      |   S(multi)   |   S(multi)  |  S(single)  | Unknown |
| Neig. Collective Ops  |   S(multi)  |  S(multi)   |  S(single)  | Unknown |
| One-Sided Comm.       |   S(single)  |   S(single)  |  S(single)  | Unknown |


* Tensorflow Library

|                       | Open MPI > 4.0| Open MPI < 2.0  | MPICH | Others |
| ----------------------|:-------------:| ---------------:|------:| ------:|
| 3 Collective Ops      |    S(single)  |  Unknown   |  S(single)  | Unknown |
| Neig. Collective Ops  |   N/A   |   N/A  |    N/A | N/A  |
| One-Sided Comm.       |   N/A   |  N/A   |  N/A   | N/A |


## GPU case (Docker + Unix):
* Pytorch Library

|                       | Open MPI > 4.0| Open MPI < 2.0  | MVAPICH | Others |
| ----------------------|:-------------:| ---------------:|------:| ------:|
| 3 Collective Ops      |   S(multi)    | S(multi)     |  Unkown  | Unknown |
| Neig. Collective Ops  |   S(mutli)   |  S(multi)   |  Unkown  | Unkown |
| One-Sided Comm.       |   S(multi, cpu)   |  S(multi, cpu)  |    Unkown |  Unkown |


* Tensorflow Library

|                       | Open MPI > 4.0| Open MPI < 2.0  | MVAPICH | Others |
| ----------------------|:-------------:| ---------------:|------:| ------:|
| 3 Collective Ops      |    Unknown  |  Unknown   | Unknown  | Unknown |
| Neig. Collective Ops  |   N/A   |   N/A  |    N/A | N/A  |
| One-Sided Comm.       |   N/A   |  N/A   |  N/A   | N/A |

## Performance Benchmark

We have several different modes to run:

```bash
# bluefog one-sided communication
bfrun -np 4 -H woker1:2,worker2:2 [-p xxx] python examples/pytorch_benchmark.py

# bluefog neighbor ops
bfrun -np 4 -H woker1:2,worker2:2 [-p xxx] python examples/pytorch_benchmark.py --no-rma

# horovod ring allreduce
horovodrun -np 4 -H woker1:2,worker2:2 [-p xxx] python examples/pytorch_benchmark.py --no-bluefog
```