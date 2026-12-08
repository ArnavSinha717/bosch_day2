from lp2.semantic import message_part, rule_category
from lp2.textnorm import lexical_severity, normalize, parse_bgl, parse_tb, tpl_id


def test_numbers_ids_and_paths_are_masked_but_words_survive():
    assert normalize("generating core.1234") == "generating core.<*>"
    assert normalize("ciod: LOGIN chdir(/p/gb1/stella/RAPTOR/2183) failed") == "ciod: LOGIN <*> failed"
    assert normalize("link eth0 on dn228 down") == "link eth<*> on dn<*> down"


def test_random_queue_ids_do_not_create_new_templates():
    a = normalize("sendmail: jAECpUxK1: to=root relay=[10.0.0.1]")
    b = normalize("sendmail: jAB12LWJD034: to=root relay=[10.0.0.77]")
    assert a == b == "sendmail: <*> to=root relay=[<*>]"


def test_pid_dropped_and_runs_collapsed():
    assert normalize("sshd[2915]: session closed 12 34 56") == "sshd: session closed <*>"


def test_parse_bgl_and_thunderbird_headers():
    bgl = ("- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 "
           "RAS KERNEL INFO instruction cache parity error corrected")
    lab, ts, node, t = parse_bgl(bgl)
    assert (lab, ts, node) == (None, 1117838570, "R02-M1-N0-C:J12-U11")
    assert t == "KERNEL INFO instruction cache parity error corrected"
    alert = "KERNDTLB 1118 2005.06.03 R02-M1 2005-06-03 R02-M1 RAS KERNEL FATAL"   # empty message is kept
    assert parse_bgl(alert)[0] == "KERNDTLB" and parse_bgl(alert)[3] == "KERNEL FATAL "
    tb = "- 1131523501 2005.11.09 aadmin1 Nov 10 00:05:01 src@aadmin1 in.tftpd[14620]: tftp: client does not accept options"
    lab, ts, node, t = parse_tb(tb)
    assert (lab, ts, node, t) == (None, 1131523501, "aadmin1", "in.tftpd: tftp: client does not accept options")
    assert parse_tb("garbage") is None


def test_template_ids_are_stable():
    assert tpl_id("abc") == tpl_id("abc") != tpl_id("abd")


def test_lexical_severity_reads_text_only():
    assert lexical_severity("kernel panic - not syncing") == 3
    assert lexical_severity("connection refused") == 2
    assert lexical_severity("retrying in 5 s") == 1
    assert lexical_severity("session opened for user root") == 0


def test_bgl_prefix_is_not_used_for_categories():
    assert message_part("KERNEL FATAL data TLB error interrupt") == "data TLB error interrupt"
    assert rule_category("KERNEL INFO instruction cache parity error corrected") == "memory_error"
    assert rule_category("KERNEL INFO generating core.<*>") == "process_crash"
    assert rule_category("sshd: Accepted publickey for root") == "auth_security"
    assert rule_category("nothing to see here") == ""
