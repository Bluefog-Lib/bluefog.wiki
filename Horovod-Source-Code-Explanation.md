# Horovod Source Code Structure

Basically, all source code lives under the _horovod_ folder companying with same level _test_, _examples_, and _third_party_ folder. Since we use pytorch framework as our main framework so far, we only need to focus on the following folders/files:
```bash
├── ...
├── examples
│   ├── pytorch_imagenet_resnet50.py
│   ├── pytorch_mnist.py
│   ├── pytorch_synthetic_benchmark.py
│   ├── ...
├── horovod
│   ├── common
│   ├── run
│   ├── torch
│   ├── ...
├── setup.py
├── test
│   ├── common.py
│   ├── test_torch.py
│   ├── ...
└── third_party
    ├── boost
    ├── eigen
    ├── flatbuffers
    ├── gloo
    └── lbfgs
```

## Torch Python Interface
The horovd package has a very clear interface. In the python side, the user only needs to interact with three wrapper functions, compression packages, and a bunch of mpi operations. Three wrapper functions are 
1. DistributedOptimizer --- Will be discussed with details
2. broadcast_parameters --- used to make all distributed agents start with same parameters
3. broadcast_optimizer_state --- some optimizer might have some states. Used to synchronized on optimizer's states across all agents in the beginning

### DistributedOptimizer
Most interesting things happen inside of DistributedOptimizer function, which will wrap the original torch optimizer into Horovod Distributed Optimizer. A typical usage example:
```python
optimizer = hvd.DistributedOptimizer(optimizer,
                                     named_parameters=model.named_parameters(),
                                     compression=compression)
```

The example code only calls optimizer.step(). All the communication is hidden in optimizer.step()

The main structure of the class hvd.DistributedOptimizer is as follows
(`p` typically means one model.parameter)
```python
class _DistributedOptimizer(torch.optim.Optimizer):
  # set how many gradients to accumulate before a gradient descent step is conducted
  def set_backward_passes_per_step(self, passes)

  # register a hook for each layer of weights
  # when the weight p is visited, the hook function associated with it will be called
  # this is an important technique to overlap communication and computation
  # do the allreduce average operation in a backward manner
  # the gradients of the later layers will come out first, and hence they can be averaged first
  def _register_hooks(self):
     for p in model.parameters:
         # register hook for each p when backward ops comes to p.  

  # the hook function is to conduct the operation `_allreduce_grad_async(p)'
  def _make_hook(self, p)

  # this function does three operations:
  # (1) If some weight p is not averaged, run `_allreduce_grad_async(p)'
  # (2) If some weight p is averaged but failed, run `_allreduce_grad_async(p)' again
  # (3) synchornize all the async average communications
  # At last, p is replaced by the new averaged tensor.
  def synchronize(self)

  # whether to skip synchronization step or not
  def skip_synchronize(self)

  # If skip_synchronize, run the original step() function from the optimizer. There is no average for this operation
  # if not skip_synchronize, run the new defined synchronize(). The average is conducted for this operation
  def step(self, closure=None)

```


### MPI ops
The mpi ops can be classified into 5 groups:
1. init, shutdown 
2. size, local_size, rank, local_rank
3. mpi_threads_supported --- indicating whether MPI multi-threading is supported.
4. poll, synchronize
5. Collective Operations:
   * broadcast, broadcast_async  (Inplace version: broadcast_, broadcast_async_)
   * allreduce, allreduce_async  (Inplace version: allreduce_, allreduce_async_)
   * allgather, allgather_async  

The methods in group 1 to 3 are basic methods, which are defined under `horovod/common/basic.py` actually. (Then import into `horovod/torch/mpi_ops.py`.) The function implementation is actually implemented in C/C++ and imported through ctypes.CDLL, i.e. loading dynamic link libraries. For collective and synchronize operations in torch, it will use py11bind, a python/C++ interface torch used.
The logic in the python side is 
* providing input tensor, output tensor, and name
* Based on the tensor type call the correct collective operations (implementation is in C++)
* Register the returned handle in the Global `_handle_map` and map to (input, output tensor)
* `synchronize` function will wait only the handle is resolved and return the output tensor in `_handle_map`

## Python and C++ Interface
Although we focus on horovod torch interface only, the implementation of horovod is not separated for three different frameworks (tensorflow, pytorch, mxnet). In this section, we move our scope mainly on the following files
```bash
horovod
├── common
│   ├── common.cc
│   ├── global_state.h
│   ├── operations.cc
│   ├── tensor_queue.cc
│   ├── ...
├── torch
│   ├── adapter_v2.cc
│   ├── interface.h
│   ├── mpi_ops_v2.cc
│   ├── ...
```
First, let's check the `common.cc`. This file defined a lot of base classes, which will be used frequently.
```c++
enum StatusType { OK, UNKNOWN_ERROR, PRECONDITION_ERROR, ABORTED, INVALID_ARGUMENT, IN_PROGRESS };

class Status {
public:
  Status();
  static Status OK();
  static Status UnknownError(std::string message);
  ...
private:
  StatusType type_ = StatusType::OK;
  std::string reason_ = "";
  Status(StatusType type, std::string reason);
};
```
It defined a Status class with 6 states. Many mpi operations will return a Status to indicate the success or the failure. Next, there are two important pure virutal classes `OpContext` and `Tensor`. 
```c++
class Tensor {
public:
  virtual const DataType dtype() const = 0;
  virtual const TensorShape shape() const = 0;
  virtual const void* data() const = 0;
  virtual int64_t size() const = 0;
  virtual ~Tensor() = default;
};
```
This class will be inheritaged later in the `torch/adapter_v2.cc`. The virtual class will be into a real class for pytorch tensor. `OpContext` class is adapted by `TorchOpContext`, which aimed to provide sufficient information for allocating new `tensor` in correct context:
```c++
class TorchOpContext : public OpContext {
public:
  virtual Status
  AllocatePersistent(int64_t size,
                     std::shared_ptr<PersistentBuffer>* tensor) override;
  virtual Status AllocateOutput(TensorShape shape,
                                std::shared_ptr<Tensor>* tensor) override;
  ...
private:
  int device_ = CPU_DEVICE_ID;
  ::torch::Tensor output_;
};
```



Lastly, a `TensorTable` is introduced. This table storing Tensors to be reduced, keyed by a unique name. This table contains everything necessary to do the reduction.
```c++
using TensorTable = std::unordered_map<std::string, TensorTableEntry>;
struct TensorTableEntry {
  // Name of the tensor.
  std::string tensor_name;
  // Operation context.
  std::shared_ptr<OpContext> context;
  // Input tensor.
  std::shared_ptr<Tensor> tensor;
  // Pre-allocated output tensor.
  std::shared_ptr<Tensor> output;
  // Root rank for broadcast operation.
  int root_rank = 0;
  // Event indicating that data is ready.
  std::shared_ptr<ReadyEvent> ready_event;
  // GPU to do reduction on, or CPU_DEVICE_ID in case of CPU.
  int device = CPU_DEVICE_ID;
  // A callback to call with the status.
  StatusCallback callback;
};
```

The core logic of horovod is located under the `operation.cc`. From the header file, we can see it exposes a bunch of basic mpi operations here, such as init_comm, rank, size, etc. Except that, there are other thee Enqueue Functions, which basically transform input as a `Request`, record that into `TensorTableEntry`, and keep in the `horovod_global.tensor_queue`. Moving to the source file, we can see that this file defined an important global variable --- `horovod_global` and several context variables --- `mpi_context`, `gloo_context`, `gloo_context` and so on. For horovod_global, we only need to pay attention to:
```c++
// The global state shared by threads.
//
// MPI is a library that stores a lot of global per-program state and often
// requires running on a single thread. As a result, we have to have a single
// background thread responsible for all MPI operations, and communicate with
// that background thread through global state.
struct HorovodGlobalState {
  ...
  // Background thread running MPI communication.
  std::thread background_thread;
  std::shared_ptr<Controller> controller;
  TensorQueue tensor_queue;
  // Pointer to shared buffer for allgather
  void* shared_buffer = nullptr;
  ...
}
```
All magic communication happened in that background_thread. The background thread will be started at the `InitializeHorovodOnce` function. Under the `BackgroundThreadLoop`, mpi_context will be set with context_manager,  `RunLoopOnce` will be run forever before the mpi is shut down.
```c++
    // Iterate until shutdown.
    while (RunLoopOnce(state, is_coordinator));
```
`RunLoopOnce` goes through the response_list under global_state.controller. For each response, the tensor_queue in the horovod_globale is extracted out and performed.

The class `Controller` in the global state is another key interface/pure virtual class:
```c++
class Controller : public std::enable_shared_from_this<Controller> {
public:
  ResponseList ComputeResponseList(std::atomic_bool& shut_down);

  void SetRanks(const int* ranks, int nrank);
  int GetRank() { return rank_; };
  ...
protected:
  // For rank 0 to send final ready tensors to be allreaduce/allgather to other ranks.
  virtual void SendFinalTensors(ResponseList& response_list) = 0;

  // For other ranks to receive to final ready tensors.
  virtual void RecvFinalTensors(ResponseList& response_list) = 0;

  int rank_ = 0;
  int size_ = 1;
  // ranks of the horovod world
  std::vector<int> ranks_;
  ...

  // Outside dependencies
  TensorQueue& tensor_queue_;

  Timeline& timeline_;
  ...
}
```
The real implementation/inherited controller is defined under `horovod/common/ops` folder. There are variety of controller such as `mpi`, `nccl`, `gloo`, `mlsl`, etc.



