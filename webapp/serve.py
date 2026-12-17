"""Serve the annotator to other PCs on the network: HTTPS (the university network blocks plain http between PCs),
on port 443 (ANNOT_HTTPS_PORT), with a password.

    cd Annotation-Scheme
    python -m webapp.serve

* Certificate: self-signed, made on the first start in <DATA_DIR>/https/ for this PC's addresses, and made
  again when the address changes or it is about to expire. Each browser warns once ("not private" /
  "not secure"): Advanced -> Continue to the site.
* Password: <DATA_DIR>/https/password.txt (a random one is written on the first start; edit the file to change
  it, then restart), or ANNOT_PASSWORD. A browser asks for it once (any user name). This PC itself needs none
  (https://127.0.0.1).
"""
import datetime
import ipaddress
import os
import re
import secrets
import socket
import sys

from . import config


def local_ips():
    """IPv4 addresses of this PC (127.0.0.1 included)."""
    ips = {'127.0.0.1'}
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    try:
        ips.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(i for i in ips if not i.startswith('169.254.'))


def dns_names():
    """Names for the certificate: localhost and this PC's name if it is a valid DNS name (a name with an
    underscore, which certificates do not allow: other PCs then use the IP address)."""
    names = ['localhost']
    h = socket.gethostname().lower()
    if re.fullmatch(r'[a-z0-9]([a-z0-9-]*[a-z0-9])?', h):
        names.append(h)
    try:
        fq = socket.getfqdn().lower()
        if fq != h and re.fullmatch(r'[a-z0-9.-]+', fq) and '.' in fq:
            names.append(fq)
    except OSError:
        pass
    return names


def _cert_ok(cert_path, ips, names):
    from cryptography import x509
    try:
        with open(cert_path, 'rb') as fh:
            c = x509.load_pem_x509_certificate(fh.read())
    except (OSError, ValueError):
        return False
    try:
        san = c.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return False
    have_ips = {str(i) for i in san.get_values_for_type(x509.IPAddress)}
    have_names = set(san.get_values_for_type(x509.DNSName))
    left = c.not_valid_after_utc - datetime.datetime.now(datetime.timezone.utc)
    return set(ips) <= have_ips and set(names) <= have_names and left > datetime.timedelta(days=30)


def make_cert(cert_path, key_path, ips, names):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f'Annotator on {socket.gethostname()}')])
    now = datetime.datetime.now(datetime.timezone.utc)
    san = [x509.IPAddress(ipaddress.ip_address(i)) for i in ips] + [x509.DNSName(n) for n in names]
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName(san), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    with open(key_path, 'wb') as fh:
        fh.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                   serialization.NoEncryption()))
    with open(cert_path, 'wb') as fh:
        fh.write(cert.public_bytes(serialization.Encoding.PEM))


def password(d):
    if os.environ.get('ANNOT_PASSWORD'):
        return os.environ['ANNOT_PASSWORD'], 'ANNOT_PASSWORD'
    p = os.path.join(d, 'password.txt')
    if not os.path.isfile(p):
        with open(p, 'w', encoding='utf-8') as fh:
            fh.write(secrets.token_urlsafe(9) + '\n')
    with open(p, encoding='utf-8') as fh:
        pw = fh.read().strip()
    if not pw:
        sys.exit(f'{p} is empty: write a password in it.')
    return pw, p


def main():
    d = os.path.join(config.DATA_DIR, 'https')
    os.makedirs(d, exist_ok=True)
    cert, key = os.path.join(d, 'cert.pem'), os.path.join(d, 'key.pem')
    ips, names = local_ips(), dns_names()
    if not (os.path.isfile(key) and _cert_ok(cert, ips, names)):
        make_cert(cert, key, ips, names)
        print(f'New certificate for {", ".join(ips + names)}: {cert}')
    config.PASSWORD, where = password(d)
    port = config.HTTPS_PORT
    sfx = '' if port == 443 else f':{port}'
    others = [i for i in ips if i != '127.0.0.1']
    print('\nAnnotator over HTTPS')
    for i in others:
        print(f'  other PCs:  https://{i}{sfx}')
    print(f'  this PC:    https://127.0.0.1{sfx}   (no password)')
    print(f'  password:   {config.PASSWORD}   (any user name; from {where})')
    print('  Each browser warns once about the certificate: Advanced -> Continue to the site.\n')
    import uvicorn
    try:
        uvicorn.run('webapp.server:app', host='0.0.0.0', port=port, ssl_keyfile=key, ssl_certfile=cert)
    except OSError as e:
        sys.exit(f'Cannot listen on port {port}: {e}. Another program may use it; try ANNOT_HTTPS_PORT=8443.')


if __name__ == '__main__':
    main()
