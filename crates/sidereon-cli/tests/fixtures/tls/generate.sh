#!/bin/sh
# Offline TLS certificates for the live NTRIP tests. Run from this directory:
#
#   sh generate.sh
#
# Every key is ECDSA P-256 and every certificate is valid for 36500 days.
#
# ca.der              test trust root "Sidereon test root"
# localhost.der       server certificate for DNS:localhost, issued by ca.der
# localhost.key.der   its PKCS#8 private key
# mismatch.der        server certificate for DNS:mismatch.invalid, issued by ca.der
# mismatch.key.der    its PKCS#8 private key
# untrusted.der       server certificate for DNS:localhost, issued by a root
#                     that is not in any trust store the tests build
# untrusted.key.der   its PKCS#8 private key
#
# The roots' private keys are discarded.
set -eu

days=36500
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/openssl.cnf" <<'EOF'
[req]
distinguished_name = dn
prompt = no

[dn]
CN = unused

[root]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash

[server_localhost]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = DNS:localhost
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid

[server_mismatch]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = DNS:mismatch.invalid
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
EOF

key() {
    openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$work/$1.pem"
}

root() {
    key "$1"
    openssl req -x509 -new -config "$work/openssl.cnf" -extensions root \
        -key "$work/$1.pem" -subj "/CN=$2" -days "$days" -sha256 \
        -out "$work/$1.crt"
}

server() {
    # server <output name> <issuer> <serial> <common name> <extension section>
    key "$1"
    openssl req -new -config "$work/openssl.cnf" -key "$work/$1.pem" \
        -subj "/CN=$4" -out "$work/$1.csr"
    openssl x509 -req -in "$work/$1.csr" -CA "$work/$2.crt" -CAkey "$work/$2.pem" \
        -set_serial "$3" -days "$days" -sha256 \
        -extfile "$work/openssl.cnf" -extensions "$5" \
        -outform DER -out "$1.der"
    openssl pkcs8 -topk8 -nocrypt -in "$work/$1.pem" -outform DER -out "$1.key.der"
}

root ca "Sidereon test root"
root other "Sidereon untrusted test root"
openssl x509 -in "$work/ca.crt" -outform DER -out ca.der

server localhost ca 2 localhost server_localhost
server mismatch ca 3 mismatch.invalid server_mismatch
server untrusted other 4 localhost server_localhost
