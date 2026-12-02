## HIDDENECHO: MITIGATING NOISE AMPLIFICATION

## IN DIFFERENTIALLY PRIVATE LLMS WITH HIDDEN-

## STATE CORRECTION

∗ Wenhao Li & Kunhao Li School of Software Engineering South China University of Technology Guangzhou, China wenhaoli-lwh@outlook.com, kunhomlihf@gmail.com

† Lei Yang School of Software Engineering South China University of Technology Guangzhou, China sely@scut.edu.cn

ABSTRACT

The rise of large language models (LLMs) has driven the adoption of Model-as- a-Service (MaaS). However, transmitting raw text to servers raises critical privacy concerns. Existing approaches employ deep neural networks (DNNs) or differ- ential privacy (DP) to perturb inputs. Yet, these approaches suffer notable lim- itations: DNN-based methods often require task-specific pre-training, and con- ventional DP techniques, though privacy-preserving, suffer from noise amplifi- cation as perturbed inputs propagate through the deep transformer layer, lead- ing to significant degradation in downstream task performance. To alleviate this, we propose HiddenEcho, an end-to-end framework with client noise correc- tion, where hidden states are sent from the server to the client and refined by a lightweight module using both embeddings and intermediate representations. HiddenEcho suppresses inter-layer noise amplification without pretraining, ef- fectively preserving task-relevant signals under DP constraints. To further reduce communication, HiddenEcho incorporates gradient-based hidden layer selec- tion and information bottleneck compression, reducing communication cost while preserving essential task information. Experiments across text classification and generation tasks demonstrate that HiddenEcho achieves up to 46.89% perfor- mance improvement over DP baselines, over 85% communication reduction, and up to 72.52% faster training compared to existing denoising approaches, estab- lishing a new privacy-utility trade-off for privatized LLMs. Codes are available at https://github.com/liwh011/hidden-echo.

1 INTRODUCTION

The advancement of large language models (LLMs) has profoundly transformed scientific re- search Kulmanov et al. (2024); VM et al. (2024); Li et al. (2023b); Yang et al. (2024b). The substantial computational costs associated with the growing number of parameters in LLMs have driven the emergence of the Model-as-a-Service (MaaS) paradigm. MaaS offers a platform for users without access to high-performance computing resources, enabling them to leverage LLMs for var- ious purposes, including inference, fine-tuning, and the development of customized agents (David et al., 2014). Nevertheless, MaaS also raises significant security concerns. Specifically, sensitive in-

∗ Equal contributions. † Corresponding author.

Client Server

Train Dataset

Perturbed Dataset DP

(a) LDP Poor task performance

(b) HiddenEcho Good task performance

Denoise Module LLM

Figure 1: Mean squared error (MSE) between clean hidden states and noisy hidden states under different privacy budgets based on Qwen2-1.5B (Yang et al., 2024a) with 27 hidden layers retaining on the server side on the MRPC dataset (Wang et al., 2018).

formation, such as personally identifiable information (PII), including names, phone numbers, email addresses, and financial details, may be exposed when users upload data to LLM vendors. Privacy protection for LLMs in the MaaS framework mainly relies on cryptography-based and perturbation-based methods. While cryptographic techniques like secure multiparty computa- tion (Hou et al., 2024) and homomorphic encryption (Liu & Liu, 2023) provide strong security, their high computational overhead makes them impractical for resource-constrained clients. In contrast, perturbation-based methods have gained attention because of their flexibility to add perturbations to the data as a privacy-preserving mechanism. For instance, deep neural network (DNN)-based perturbation methods leverage learned data distributions to generate perturbed data that can deceive adversaries. However, these approaches typically require pretraining phases for the whole training, limiting their practicality. Differential privacy (DP) as a perturbation-based method with lower computational overhead, has emerged as an alternative. It introduces noise of a specified intensity to the input on the client side before transmitting it to the server. For example, Qu et al. (Qu

2 et al., 2021) proposed adding dχ-DP noise (based on χ distance to prevent reconstruction of the original data) to text embeddings, achieving enhanced privacy protection at the cost of reduced accu- racy. However, when such noise is left unprocessed, it leads to significant performance degradation in downstream tasks when applied to LLM. Mai et al. (Mai et al., 2024) improve this issue with their SnD framework, which involves pretraining a denoising module on the server and deploying it on the client. This approach filters out a part of noises and enhances model performance. Nevertheless, Experiments show that differential privacy noise in text embeddings is progressively amplified through LLM transformer blocks, leading to increasing MSE and significant performance degradation, as seen in the ”LDP(dχ) (η=100)” curve in Fig 1. Existing denoising methods, relying on pretraining and disconnected from LLM dynamics, fail to mitigate inter-layer noise effectively. Based on this, we propose an end-to-end framework HiddenEcho that integrates noise correction in the MaaS to protect data privacy in LLMs. Unlike existing denoising approaches: (1) it eliminates the need for pretraining, enabling effective denoising of inter-layer noise from the server; (2) it fully leverages the internal hidden layer information of LLMs, optimizing their performance; and (3) Con- sidering the communication overhead between the client and server, we introduce a gradient-based hidden layer filter to identify and select critical hidden layers, alongside an information bottleneck- based dimension reducer to retain essential information from the hidden states. This design enables near-complete noise correction with minimal data transmission, striking an effective balance be- tween communication efficiency and model performance. As illustrated by the ”HiddenEcho ” curves in Fig 1, in the final hidden layer, HiddenEcho (η=100) reduces noise (14.69 → 8.31) by 43.43% compared to LDP(dχ) (η=100).

In summary, our contributions are: ❶ We identify and analyze the critical issue of noise amplification in LLMs under differential privacy, where injected noise grows progressively through hidden layers, severely degrading model performance. ❷ We propose HiddenEcho, an end-to-end framework that enables pretraining-free, progressive noise correction via client-side denoising guided by hidden states from server, which is applicable to both inference and fine-tuning with balanced privacy, utility, and communication cost. ❸ We evaluate HiddenEcho in MaaS scenarios, showing up to 46.89% performance gain in text classification over baselines, over 85% communication reduction with HiddenEcho, and 72.52% faster denoising compared to existing methods.

2 RELATED WORKS

Privacy Preservation for LLMs Privacy preservation in LLMs has become critical with widespread deployment (Miranda et al., 2024). Existing approaches fall into cryptographic and perturbation-based methods. Cryptographic techniques, such as secure multi-party computa- tion (Hou et al., 2024) and homomorphic encryption (Hao et al., 2022; Liu & Liu, 2023), offer strong privacy guarantees but incur high computational costs and are limited to defending against external adversaries, making them impractical for resource-constrained clients. Perturbation-based methods provide a more flexible trade-off between privacy and utility. While some approaches per- turb model outputs (Liu et al., 2019) or use adversarial training (Coavoux et al., 2018a), differential privacy has emerged as a popular choice in the MaaS paradigm due to its lightweight noise injection into embeddings (Lyu et al., 2020; Qu et al., 2021; Shen et al., 2023; Li et al., 2023a). However, DP noise is amplified through transformer layers, degrading model performance. SnD (Mai et al.,

2024. introduces a client-side denoising module to mitigate this effect, but fails to fully address

noise propagation across deep transformer blocks—a challenge our work aims to resolve.

3 PRELIMINARIES

3.1 THREAT MODELS

For language models, attackers typically aim to extract sensitive information from the original user data. We consider a split MaaS deployment in which the client hosts the embedding layer and the server hosts the remaining model Shen et al. (2023). They follow the protocol but may attempt to infer additional information from observed artifacts. An attacker may be either (i) a malicious service provider), or (ii) an eavesdropper possessing any subset of the following: ❶ Perturbed embeddings: the attacker observes perturbed token embeddings Ψ(x) = E(x)) + δ submitted by the client. ❷ Embedding layer parameters: the attacker observes the embedding matrix Wemb used to map tokens to vectors. As highlighted in (Song & Raghunathan, 2020; Shen et al., 2023), Embedding Inversion Attacks (EIA) and Attribute Inference Attacks (AIA) represent significant privacy threats in machine learning:

l×d Definition 1 (Embedding Inversion Attack (EIA)) Given perturbed embeddings Ψ(x) ∈ R and the embedding matrix Wemb, the goal is to reconstruct each token t is recovered by

vˆt = arg min ∥Wemb[v] − Ψ(x)∥2.

v∈V

Definition 2 (Attribute Inference Attack (AIA)) Let a ∈ A be a sensitive attribute. Given auxil- iary labeled samples S = {(˜xi, a˜i)}, the attacker trains

l×d fw : R → A

on (Ψ(˜xi), a˜i) and predicts aˆ = fw(Ψ(x)) for target x.

3.2 PROBLEM DEFINITION

Based on threat models, we focus on the privacy concerns associated with data transfer between the client and server when utilizing LLMs in the MaaS. In this scenario, the client holds a private dataset X = {x1, x2, · · · , xn}. Following a split learning framework Gupta & Raskar (2018); Zhang et al. (2023b), we mitigate the client’s resource constraints by deploying the word embedding

Layer Dimension Forward Denoise Module LLM

Filter Reducer Dimensionally Propagation

Reduced Hidden States Backward PEFT

Propagation Modules Server Trainable

Step 6 Step 4 Step 5 Transfer Parameters Step 3 Hidden

Filter layers Down-sample feed into LLM States ···

hidden states

Noisy Denoised Step 1 Step 2 Embeds Hidden State Embed Perturbe tokens embeds

Step 8 Denoise Loss Step 7 Step 9 Step 10 Step 11 Client

Down-sample Up-sample Task-specific Calculate Embeds

clean embeds Dimensionally denoised processing loss

Reduced result

Denoise Task Tokens Embed Layer Perturbation Embeds

Module Head

Figure 2: Framework of HiddenEcho. The denoise module is deployed on the client side, and the operations related to LLM’s hidden layer of the Down-sampling, Layer Filter, and Dimension Reducer are deployed on the server side.

layer E of the LLM on the client, while the remaining layers are hosted on the server. To ensure privacy, perturbations based on differential privacy, denoted as δ, are applied to the embeddings on the client. The optimization of the global LLM after incorporating these perturbations can be formalized as follows:

1 X ∗ θ = arg min L(θ, Ψ(E(xi) + δ)). (1)

θ |X|

xi∈X Here, θ are the model parameters to be optimized, and Ψ denotes a denoising module. To enhance the feedback received by the client from the server, the design of an effective Ψ for mitigating the impact of added noise on the model’s outputs is crucial.

4 METHODOLOGY

HiddenEcho leverages a hidden layer correction to address noise amplification in LLMs. Under the split learning framework, HiddenEcho reduces transmission significantly with only a minor performance trade-off. Fig. 2 and Algorithm 1 provide detailed descriptions. The complexity anal- ysis, theoretical justification, and comparison with DP are presented in Appendix D, F, G.

4.1 FULL NOISE CORRECTION

In HiddenEcho, server-side hidden layer states are transmitted back to the client for correction. This process is designed to be integrated with the fine-tuning of the LLM.

n×d Perturbation Tokenized texts are converted to embeddings E = E(xi) ∈ R on the client, where n is the sequence length and d is the hidden size of the server-side LLM. To ensure privacy,

′ noise is added to embeddings, yeilding E = E + δ, which are then transmitted to the server.

′ Server-side Forward Propagation The server inputs the noisy embeddings E into the LLM B.

′ During forward propagation, intermediate hidden states H = B(E) = {H0, · · · , HL−1} are col- lected from all L layers. However, injected noise progressively distorts the hidden states’ feature space, which prevents LLM from effectively learning the task information. Consequently, a denois- ing mechanism is crucial to correct these hidden states for effective task learning.

Denoising The client-side denoising module refines the hidden states received from the server. Drawing inspiration from the LST method (Sung et al., 2022), which uses a dimension-reduced LLM as a side network for downstream task learning, the denoising module takes the initial noise-free

embedding and the hidden states of the LLM on the server side as input. By utilizing the information

denoised contained in the initial embedding, it generates optimized hidden states: H = D(E, H), where D is the denoise module.

′ The denoise module has a hidden size of d = d/r, where r is the reduction factor, and has L layers. Each layer i contains a transformer Ti and a gate vector gi. To integrate the server-side hidden states, the input to layer i is a combination of Hi and the previous layer’s output Ai−1, with the gate vector gi controlling the proportion of this mixture. The proportion is computed by μi = sigmoid(gi). Thus, the input to the transformer Ti is

dn Zi = μiAi−1 + (1 − μi)H, (2)

i ′ dn n×d dn dn where H ∈ R is the downsampled Hi. Specifically, for the first layer Ai−1 = E, E

i also represents the downsampled E. The gating mechanism adjusts the influence of the server-side hidden states on the denoising process, ensuring that the refined hidden state optimally balances the client-side and server-side information. To further enhance the learning ability of the denoise module, residual connections are introduced, which propagate the information of the initial embeddings to the deeper layers, preserving the in- tegrity of the original signals during denoising. The output of layer i is recursively defined as:

Ai = Ai−1 + Ti(Zi). (3)

The downsampling process, along with the subsequent upsampling, is learned by linear layers on the server side to reduce communication cost:

dn dn H = W (Hi), (4)

i i

dn dn E = W (E). (5)

Emb

The final output AL−1 of the denoising module is then upsampled back to the original dimension d to create the denoised hidden state:

denoised up H = W (AL−1). (6)

Optimization The denoised hidden state is fed into a task-specific head to generate predictions, and the corresponding loss is computed for model optimization. For classification tasks, the head outputs logits, and cross-entropy loss is applied:

task denoised yˆ = W (H), (7)

X L(ˆy, y) = − yi log(ˆyi), (8)

i where y represents the vector of ground-truth labels. Both the denoising module and the task-specific parameters are optimized to minimize this loss, improving classification accuracy and denoising effectiveness. This ensures denoised hidden states effectively contribute to the task performance.

4.2 COMMUNICATION OVERHEAD REDUCTION

While leveraging all intermediate hidden states yields strong denoising performance, the resulting communication overhead limits practicality. To address this, HiddenEcho incorporates a hidden layer filter and a dimension reducer, effectively balancing model performance with communication efficiency and reducing transmission costs without notable performance loss.

Hidden Layer Filter Transmitting all intermediate hidden states between server and client incurs prohibitive communication costs. We observe that not all layers contribute equally to the final output, suggesting that selectively transmitting only the most informative layers could maintain performance while reducing overhead. To quantify the contribution of each hidden layer to the final output, a gradient-based filter is de- signed. For a given layer i(i < L − 1), we gradually vary the value of its hidden state from 0 to Hi

S and observe the corresponding changes in the output of the last layer. Denoting T as layer i of the

i server-side LLM, we have:

ˆ S S ˆ HL−1 = T ◦ ... ◦ T ( Hi), (9)

L−1 i where Hˆ is the current value of layer i, and Hˆ is the output of the last layer corresponding to

i L−1 the hidden state Hˆ. ◦ signifies the sequential application of layers, with each layer’s output feeding

i into the next layer in the sequence. The layer’s contribution Ci is defined by the cumulative gradient of these output changes:

Z

Hi ˆ

∂ HL−1 C = H d Hˆ. (10)

i i i

∂ Hˆ 0 i

However, in practice, calculating the continuous integral is computationally challenging. Follow- ing (Dai et al., 2022), we approximate the integral using Riemann summation with m steps:

m H X ∂ Hˆ

i L−1 Ci = . (11)

m ∂ Hˆ

j=1 i ˆ

Hi=(j/m)Hi

This calculation is performed before fine-tuning. A small subset is sampled from the training dataset. Each sample undergoes standard preprocessing: tokenization, embedding, and perturbation, but not denoising. The server computes the layer contributions for each sample using Eq. (11) and averages these contributions across all samples. Layers with the highest k contributions are selected to minimize communication overhead while maintaining performance, where k is a small hyperparameter. During each forward pass, only these layers’ hidden states are transmitted, significantly reducing communication costs. Upon receiving these hidden states, the client’s denoising module correspondingly skips unselected layers, acceler- ating computation and lowering resource requirements.

Dimension Reducer While layer selection reduces the number of transmitted states, each hidden state remains high-dimensional. Projecting the hidden states of the server-side LLM using linear layers is often effective, but it may fail to learn optimal representations due to the lack of explicit optimization objectives. We address this by applying the information bottleneck technique (Alemi et al., 2017) to compress hidden states while preserving task-relevant information. In HiddenEcho, we formulate dimension reduction as an information bottleneck problem: min-

′ imize the mutual information (MI) between the noisy embedding E and the downsampled hidden

dn denoised states H, while maximizing the MI between the denoised output H and the downsampled

i

dn hidden states H. The corresponding loss function is:

i

n−1 1 X IB ′ dn denoised dn L = I(E; H) − βI(H; H). (12)

i i n

i=0 Consequently, the overall model optimization loss is a combination of the task loss and the informa- tion bottleneck loss, weighted by α, β:

IB L = L(ˆy, y) + αL. (13)

Although exact MI computation for high-dimensional variables is inherently challenging (Belghazi et al., 2018), an exact value is often unnecessary for optimization. Based on this, MINE (Belghazi et al., 2018), a neural network-based approach, is employed to estimate MI effectively. MINE uses a statistics network to learn a function fθ that maximizes the difference between its expectation over the joint distribution P (X, Y ), and the exponential expectation over the product of the marginal dis- tributions P (X)P (Y ). The estimated MI is then approximated by the supremum of this difference. Mathematically, this can be expressed as

