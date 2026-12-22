#!/bin/bash
# Generate short test utterances locally with the macOS speech synthesizer.
set -euo pipefail
dir="${1:?provide a temporary output directory}"
mkdir -p "$dir"
generate() {
    say -v "$2" -o "$dir/$1.aiff" "$3"
    afconvert -f WAVE -d LEI16@16000 -c 1 "$dir/$1.aiff" "$dir/$1.wav"
}
generate en Samantha "Please send me the address when you get home. I will see you for dinner tonight."
generate es Mónica "Mándame la dirección cuando llegues a casa. Nos vemos esta noche."
generate de Anna "Schick mir bitte die Adresse, wenn du nach Hause kommst."
generate fr Thomas "Envoie-moi ton adresse quand tu arrives à la maison."
generate it Alice "Mandami il tuo indirizzo quando arrivi a casa."
generate nl Xander "Stuur me je adres als je thuis bent."
generate pl Zosia "Wyślij mi swój adres, kiedy wrócisz do domu."
