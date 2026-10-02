# Audit checkpoint HuBERT–HiFi-GAN ufficiali

Aggiornato: 2 ottobre 2026.

## Esito

I checkpoint ufficiali rendono possibile una valutazione zero-shot rigorosa entro le
risorse Kaggle. Non autorizzano ancora un fine-tuning: prima bisogna verificare runtime
Fairseq, qualità cross-dataset e assenza di leakage usando soltanto l'audio degradato.

La precedente configurazione 05c non riproduceva il metodo pubblicato. Usava feature
HuBERT continue, nessun codebook o speaker embedding, un decoder compatto addestrato
direttamente sui soli campioni mancanti e nessun discriminatore. Il checkpoint
ufficiale VCTK usa invece 500 unità HuBERT discrete, embedding di contenuto da 128,
d-vector del parlante da 128 e un generatore HiFi-GAN da circa 55 MB preaddestrato.

## Asset minimi per inferenza

Repository: [jacquelm/speech-inpainting](https://huggingface.co/jacquelm/speech-inpainting),
revisione `23c18158358f9408642ec8de4018c1f394ad3843`. Codice originale:
[speech-inpainting](https://gricad-gitlab.univ-grenoble-alpes.fr/huebert/speech-inpainting).

| File | Byte | SHA-256 LFS | Scopo |
|---|---:|---|---|
| `I_da/hubert_large.pt` | 3.799.512.571 | `c345287731fb3225a5cd0018fa5be4d8e87dd822a23e5410ef86db8544fcdcc3` | encoder Fairseq esatto usato dal codebook |
| `I_da/hubert_large_km500.bin` | 8.932.935 | `492ca017b52b0764a92cd2a3e7382c58f015ea9cfb0ae214c1c15e02abd4c5ea` | quantizzatore VCTK a 500 cluster |
| `I_da/vctk_hubert_large_500/g_00400000` | 55.279.980 | `c8ea2e3fa62fabb8ac21dbcccc63c5850541fbaa421f76f940d4d904cab72799` | generatore preaddestrato a step 400.000 |
| `I_da/dvector-step250000.pt` | 5.714.361 | `ca2cec7aa1e74d2aad9d141546a712a08984905b28e70fc10c9534862ddebeaa` | speaker encoder |
| `I_da/wav2mel.pt` | 55.707 | `b6d5c3fb563fe1ad4479dbd82665f211f8b62d108313aa6cdb384c7cf0b0a536` | frontend dello speaker encoder |
| `I_da/vctk_hubert_large_500/config.json` | 1.843 | file Git ordinario | configurazione generatore |

Totale: circa 3,87 GB decimali, 3,60 GiB. Per la sola inferenza non servono
`do_00400000` (959,6 MB), optimizer o checkpoint LJSpeech. I pesi sono pubblicati con
metadato CC BY 4.0; il codice GitLab è CC BY-NC 4.0. L'uso accademico richiede
attribuzione e resta non commerciale per il codice.

## Compatibilità con ProjectDL

- frequenza 16 kHz e hop dei codici 320 campioni: compatibili;
- inglese multi-speaker VCTK: trasferimento plausibile a LibriTTS-R, ma non dimostrato;
- d-vector continuo: può rappresentare speaker LibriTTS-R non presenti nei 109 speaker
  VCTK e non dipende da un ID chiuso;
- il checkpoint VCTK pubblicato ha `f0_stats=false`: non usa F0 e non richiede pitch
  pulito/oracle;
- codebook e generatore richiedono le feature dell'esatto checkpoint Fairseq Large;
  sostituirlo con HuBERT Base o con un checkpoint Transformers non è un confronto valido;
- il codice è stato scritto per Torch 2.0.1/Fairseq e può richiedere adattamenti alla
  versione Python/Torch corrente di Kaggle.

Il primo run su Kaggle Python 3.12 ha confermato il problema noto dei default mutabili
in Fairseq 0.12.2. Il notebook applica ora, prima dell'import, la migrazione a
`field(default_factory=...)` proposta upstream per gli undici campi di `FairseqConfig`.
La patch è verificata elemento per elemento e registra gli hash del file prima e dopo;
non modifica modello, inferenza o checkpoint.

Il secondo tentativo ha superato la patch Fairseq e ha esposto lo stesso problema in
Hydra 1.0.7, dipendenza obbligatoria di quella release. Il setup corregge ora anche i
nove default annidati di `hydra/conf/__init__.py`, con gli stessi controlli e hash.

Il terzo tentativo ha superato entrambe le modifiche ma `hydra_init` di Fairseq ha
inoltrato a OmegaConf il sentinel `dataclasses.MISSING`, perché il codice 0.12.2 legge
solo `Field.default`. Il setup materializza ora `Field.default_factory()` quando
presente e registra anche l'hash di `fairseq/dataclass/initialize.py`.

Il quarto tentativo ha superato l'inizializzazione centrale ed è arrivato alle
configurazioni dei modelli, dove `TransformerConfig.encoder` presentava lo stesso
default mutabile. Il setup esegue ora una migrazione generale conservativa prima
dell'import: tramite AST seleziona soltanto campi diretti di classi `@dataclass` con
forma annotata `x: Classe = Classe()`, li converte a `field(default_factory=Classe)`,
ricompila ogni file e registra percorso, numero di campi e hash prima/dopo.

## Leakage da eliminare

Lo script ufficiale calcola HuBERT, codici esterni al gap e d-vector anche dalla
waveform pulita completa. In ProjectDL questo non è consentito: il clean è solo target.
La nostra valutazione deve quindi:

1. estrarre tutti i codici dalla sola waveform degradata;
2. estrarre il d-vector dalla waveform degradata o dalle regioni osservate;
3. non usare codici, F0, embedding o timing derivati dal clean;
4. comporre rigidamente il risultato con l'input fuori dalla maschera;
5. usare validation e tenere il test non istanziato.

Questa modalità è più difficile di quella dello script dimostrativo ufficiale, ma è
l'unica coerente con la domanda scientifica del progetto.

## Prova autorizzata

Prima di qualunque fine-tuning eseguire un gate zero-shot su 24 esempi validation
bilanciati per severity:

- nessun training;
- asset fissati alla revisione e agli hash LFS ufficiali;
- misurazione download, spazio, tempo, VRAM e compatibilità runtime;
- copy-input e Wave-U-Net come riferimenti;
- ascolto clean/degraded/zero-shot;
- errore osservato esattamente zero;
- controllo automatico che nessun tensore clean entri nell'encoder o nel d-vector.

Se il checkpoint produce audio valido e almeno un segnale positivo su medium/severe,
si potrà progettare un fine-tuning del solo generatore. In caso contrario la linea
HuBERT viene chiusa senza spendere GPU aggiuntiva e si procede con Wave-U-Net+testo.

## Stima fine-tuning, solo se il gate zero-shot passa

Il generatore pesa circa 55 MB; con i discriminatori e AMP dovrebbe rientrare in una
T4 da 16 GiB. Feature discrete e d-vector possono essere precomputati una volta. Una
prima fase da 20–50 mila update è plausibile in una sessione Kaggle da 12 ore, ma la
stima va sostituita con un benchmark di 200 update. Il training originale arriva a
400.000 step e non è riproducibile integralmente nel budget del progetto.

Il notebook `notebooks/kaggle_04d_official_hubert_zero_shot.ipynb` implementa questo
gate, compresi hash, firma degraded-only e confronto paired con Wave-U-Net. Scaricare i
3,87 GB soltanto durante la sua esecuzione Kaggle; non iniziare fine-tuning prima di
averne esaminato il risultato.
