# Benchmark MPI: round-trip com quatro modos de envio

## Arquivos
- `job0.c`: um mesmo programa compilado em quatro modos (`MPI_MODE=0..3`).
- `worker0.sh`: compila e executa cada modo com exatamente dois ranks no Slurm.
- `execute0.sh`: submete o job.
- `plot.py`: gera os gráficos a partir dos CSVs.
- `generate_pdf.sh`: reúne códigos, logs e CSVs em HTML.

## Execução
Coloque todos os arquivos na mesma pasta no cluster. Garanta que `mpicc`, `srun`,
Python 3 e Matplotlib estejam disponíveis. Se necessário, carregue o módulo MPI
apropriado antes de submeter.

```bash
chmod +x execute0.sh worker0.sh generate_pdf.sh
./execute0.sh
```

Após o job terminar:
```bash
python3 plot.py
./generate_pdf.sh
```

O job grava `data/output_<JOBID>.log` e um CSV por modo.

## Métrica
Cada iteração é uma troca completa: rank 0 envia `N` bytes ao rank 1 e recebe
os mesmos `N` bytes de volta. `avg_roundtrip_us` é o tempo total medido no rank 0,
dividido pelo número de iterações. A coluna `bandwidth_MB_s` conta os dois sentidos
(2*N bytes por round-trip).

## Observação sobre MPI_Rsend
`MPI_Rsend` só é válido quando o recebimento correspondente já foi iniciado.
Por isso, o modo Rsend posta `MPI_Irecv` nos dois ranks e usa `MPI_Barrier`
antes dos envios prontos. Essa barreira acrescenta custo à medição dessa versão;
considere isso ao interpretar a comparação.

## Interpretação esperada
Para mensagens pequenas, o tempo tende a ser dominado pela latência fixa de
iniciar e completar a comunicação. À medida que o tamanho cresce, o custo de
transferir os bytes cresce e a largura de banda passa a ter maior influência.
O ponto de transição depende da rede, da implementação MPI, do posicionamento
dos processos e do protocolo interno usado pela biblioteca. Use os dados medidos,
não valores presumidos, para localizar essa transição.
