# 01 CUDA 入门

状态：理论、图解、CPU 索引演示及[完整 CUDA 实验](../../kernels/basics/vector_add/README.md)已提供；H20 正确性、计时与内存检查已通过。

先读 [线程与 GPU 执行](../../docs/hardware/execution.md)，再读 [同步与异步](../../docs/prerequisites/05-synchronization.md)。环境与编译概念见 [软件栈](../../docs/software-stack/README.md)。

学习目标：用线程编号选取元素，说明分配、拷贝、启动、等待与错误检查的顺序。能回答为什么 1000 个元素启动 1024 个线程时必须检查边界。

开始阅读 [向量相加完整理论样章](vector-add.md)，按文末题目和脚本检查线程覆盖。

再运行 [C++ 主机程序与 Python 实验](../../kernels/basics/vector_add/README.md)，逐步跟踪内存分配、拷贝、启动、等待、验证和释放。通过[环境入口](../../docs/setup/README.md)选择已验证的运行路径。
