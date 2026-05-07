"""
é²æ£’æ€§æµ‹è¯• â€” ä¸€é”®éªŒè¯æ‰€æœ‰è¾¹ç•Œæƒ…å†µ
è¿è¡Œ: cd backend && venv\Scripts\python.exe test_robustness.py
"""
import sys, os, tempfile, shutil
sys.path.insert(0, os.path.dirname(__file__))
from utils.validators import load_and_validate_csv, DataValidationError

PASS, FAIL = 0, 0
tmpdir = tempfile.mkdtemp(prefix='robustness_test_')

def test(name, content, should_pass=True):
    global PASS, FAIL
    path = os.path.join(tmpdir, f'{name}.csv')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    try:
        df, meta = load_and_validate_csv(path)
        if should_pass:
            print(f'  âœ… {name}: é€šè¿‡ â€” {meta["n_rows"]}è¡Œ x {meta["n_features"]}ç‰¹å¾')
            PASS += 1
        else:
            print(f'  âŒ {name}: åº”æ‹’ç»ä½†é€šè¿‡äº† ({meta["n_rows"]}è¡Œ)')
            FAIL += 1
    except DataValidationError as e:
        if not should_pass:
            print(f'  âœ… {name}: æ­£ç¡®æ‹’ç» â€” {e}')
            PASS += 1
        else:
            print(f'  âŒ {name}: ä¸åº”å¤±è´¥ â€” {e}')
            FAIL += 1

print('=' * 60)
print('é²æ£’æ€§æµ‹è¯•å¥—ä»¶')
print('=' * 60)

# â”€â”€â”€ åº”è¯¥é€šè¿‡çš„ â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print('\nðŸ“ åˆæ³•æ•°æ®ï¼ˆåº”é€šè¿‡ï¼‰:')

test('æ­£å¸¸100è¡Œ', 'a,b,c\n' + '\n'.join(f'{i},{i*2},{i*3}' for i in range(100)))

test('å«æ—¶é—´åˆ—', 'time,a,b\n' + '\n'.join(f'2020-01-{i+1:02d},{i},{i*2}' for i in range(100)))

test('å«NaNåˆ—ä½†å¯å¡«å……', 'a,b,c\n' + '\n'.join(f'{i},{i*2},NaN' for i in range(100))
     + '\n'.join(f'{i},{i*2},{i*3}' for i in range(100, 200)))

# â”€â”€â”€ åº”è¯¥æ‹’ç»çš„ â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print('\nðŸš« è„æ•°æ®ï¼ˆåº”æ‹’ç»ï¼‰:')

test('ç©ºæ–‡ä»¶', '', should_pass=False)

test('åªæœ‰è¡¨å¤´', 'a,b,c', should_pass=False)

test('åªæœ‰5è¡Œ', 'a,b\n' + '\n'.join('1,2' for _ in range(5)), should_pass=False)

test('å…¨é›¶åˆ—', 'a,b,c\n' + '\n'.join('0,0,0' for _ in range(200)), should_pass=False)

test('æ— ç©·å¤§å€¼', 'a,b\n' + '\n'.join(f'{i},inf' for i in range(200)), should_pass=False)

test('æ— é€—å·', 'not a csv file at all\njust some text\n', should_pass=False)

test('99è¡Œï¼ˆä¸´ç•Œï¼‰', 'a,b\n' + '\n'.join(f'{i},{i*2}' for i in range(99)), should_pass=False)

# â”€â”€â”€ æ¸…ç† â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
shutil.rmtree(tmpdir, ignore_errors=True)

print('\n' + '=' * 60)
print(f'ç»“æžœ: {PASS} é€šè¿‡ / {PASS + FAIL} æ€»è®¡')
if FAIL == 0:
    print('ðŸŽ‰ å…¨éƒ¨é€šè¿‡ï¼')
else:
    print(f'âŒ {FAIL} ä¸ªå¤±è´¥')
print('=' * 60)
sys.exit(0 if FAIL == 0 else 1)
