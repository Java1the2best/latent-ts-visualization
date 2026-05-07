# -*- coding: utf-8 -*-
"""
Robustness test suite — run with:
    chcp 65001 && venv\\Scripts\\python.exe test_robustness.py
"""
import sys, os, tempfile, shutil, io
sys.path.insert(0, os.path.dirname(__file__))
from utils.validators import load_and_validate_csv, DataValidationError

PASS, FAIL = 0, 0
tmpdir = tempfile.mkdtemp(prefix='robtest_')

def safe_str(e):
    """Avoid cp1252 encoding crashes on Windows terminals"""
    try:
        return str(e)
    except Exception:
        return repr(e)[:80]

def test(name, content, should_pass=True):
    global PASS, FAIL
    path = os.path.join(tmpdir, name.replace(' ', '_') + '.csv')
    with io.open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    try:
        df, meta = load_and_validate_csv(path)
        if should_pass:
            print('  [PASS] %s: %d rows x %d features' % (name, meta['n_rows'], meta['n_features']))
            PASS += 1
        else:
            print('  [FAIL] %s: should reject but passed (%d rows)' % (name, meta['n_rows']))
            FAIL += 1
    except DataValidationError as e:
        if not should_pass:
            print('  [PASS] %s: correctly rejected' % name)
            PASS += 1
        else:
            print('  [FAIL] %s: should pass but rejected' % name)
            FAIL += 1

print('=' * 60)
print('Robustness Test Suite')
print('=' * 60)

print('\n--- Valid (should pass) ---')
test('normal_100_rows', 'a,b,c\n' + '\n'.join('%d,%d,%d' % (i,i*2,i*3) for i in range(100)))
test('with_time_column', 'time,a,b\n' + '\n'.join('2020-01-%02d,%d,%d' % (i+1,i,i*2) for i in range(100)))
test('nan_fillable', 'a,b,c\n' + '\n'.join('%d,%d,NaN' % (i,i*2) for i in range(100)) + '\n' + '\n'.join('%d,%d,%d' % (i,i*2,i*3) for i in range(100,200)))

print('\n--- Invalid (should reject) ---')
test('empty_file', '', False)
test('header_only', 'a,b,c', False)
test('only_5_rows', 'a,b\n' + '\n'.join('1,2' for _ in range(5)), False)
test('all_zeros_200_rows', 'a,b,c\n' + '\n'.join('0,0,0' for _ in range(200)), False)
test('inf_values', 'a,b\n' + '\n'.join('%d,inf' % i for i in range(200)), False)
test('plain_text_not_csv', 'not a csv file at all\njust some text\n', False)
test('99_rows_boundary', 'a,b\n' + '\n'.join('%d,%d' % (i,i*2) for i in range(99)), False)

shutil.rmtree(tmpdir, ignore_errors=True)

print('\n' + '=' * 60)
print('Result: %d / %d passed' % (PASS, PASS + FAIL))
if FAIL == 0:
    print('ALL PASSED')
else:
    print('%d FAILED' % FAIL)
print('=' * 60)
sys.exit(0 if FAIL == 0 else 1)
