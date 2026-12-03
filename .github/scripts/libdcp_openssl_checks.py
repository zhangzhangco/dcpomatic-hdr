#!/usr/bin/env python3
"""Backport upstream libdcp's OpenSSL 3.x/4.x compatibility fixes onto the
pinned commit (360a935) used by CI.

Usage: libdcp_openssl_checks.py <libdcp-root>

Does two things:
1. Inserts the LIBDCP_OPENSSL_IS_NOT_CONST_CORRECT / LIBDCP_HAVE_ASN1_TIME_TO_TM
   configure checks into wscript (required by main's certificate.cc/h which we
   overlay separately).
2. Enables SHA1 signatures in util.cc's dcp::init() — OpenSSL 3+ disables them
   by default, but DCP/KDM signing still relies on SHA1.

xmlsec is deliberately left on the dynamic-loading backend (xmlsec1.pc defines
XMLSEC_CRYPTO_DYNAMIC_LOADING); util.cc and certificate_chain.cc include
xmlsec/app.h unconditionally, which only compiles with that define present.
"""
import os
import sys

ANCHOR = (
    "                   define_name='LIBDCP_HAVE_NO_CHECK_TIME',\n"
    "                   use='OPENSSL',\n"
    "                   mandatory=False)\n"
)

EXTRA = '''
    # Use this as a proxy for working out whether a few things in the OpenSSL API
    # have been const-fixed.
    conf.check_cxx(fragment="""
                   #include <openssl/x509.h>
                   int main() { ASN1_STRING* foo = X509_NAME_ENTRY_get_data(nullptr); }
                   """,
                   msg='Checking if X509_NAME_ENTRY_get_data() returns a non-constant pointer',
                   define_name='LIBDCP_OPENSSL_IS_NOT_CONST_CORRECT',
                   use='OPENSSL',
                   mandatory=False)

    conf.check_cxx(fragment="""
                   #include <openssl/x509.h>
                   int main() { ASN1_TIME_to_tm(nullptr, nullptr); }
                   """,
                   msg='Checking for ASN1_TIME_to_tm',
                   define_name='LIBDCP_HAVE_ASN1_TIME_TO_TM',
                   use='OPENSSL',
                   mandatory=False)
'''

SHA1_ANCHOR = "\tOpenSSL_add_all_algorithms();\n"
SHA1_BLOCK = '''
#ifdef LIBDCP_WINDOWS
	putenv("OPENSSL_ENABLE_SHA1_SIGNATURES=1");
#else
	setenv("OPENSSL_ENABLE_SHA1_SIGNATURES", "1", 1);
#endif
'''


def patch_wscript(root):
    path = os.path.join(root, 'wscript')
    with open(path, encoding='utf-8') as f:
        s = f.read()
    if 'LIBDCP_OPENSSL_IS_NOT_CONST_CORRECT' in s:
        print('wscript: checks already present')
        return
    if ANCHOR not in s:
        raise SystemExit('ERROR: NO_CHECK_TIME anchor not found in %s' % path)
    s = s.replace(ANCHOR, ANCHOR + EXTRA, 1)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(s)
    print('wscript: inserted const-correctness + ASN1_TIME_to_tm checks')


def patch_util(root):
    path = os.path.join(root, 'src', 'util.cc')
    with open(path, encoding='utf-8') as f:
        s = f.read()
    if 'OPENSSL_ENABLE_SHA1_SIGNATURES' in s:
        print('util.cc: SHA1 enable already present')
        return
    if SHA1_ANCHOR not in s:
        raise SystemExit('ERROR: OpenSSL_add_all_algorithms anchor not found in %s' % path)
    s = s.replace(SHA1_ANCHOR, SHA1_ANCHOR + SHA1_BLOCK, 1)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(s)
    print('util.cc: enabled SHA1 signatures for OpenSSL 3+')


def main():
    root = sys.argv[1]
    patch_wscript(root)
    patch_util(root)


if __name__ == '__main__':
    main()
