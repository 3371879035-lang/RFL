"""One audit-only erratum, no artifacts changed. Use python -B audit507_recheck.py."""
from pathlib import Path
import audit507,verifyPost,inspect
from hashlib import sha256
import json
src=inspect.getsource(verifyPost.audit_post)
old="and b['seal']==sha('post.seal')"
new="and c['seal']==sha('post.seal')"
assert src.count(old)==1
assert audit507.sha('verifyPost.py')==audit507.read('lockT.json')['files']['verifyPost.py']
# b is check(post.seal)'s float; c is the post.open object containing seal.
exec(compile(src.replace(old,new),'verifyPost.py:erratum','exec'),verifyPost.__dict__)
if __name__=='__main__':
 audit507.main()
