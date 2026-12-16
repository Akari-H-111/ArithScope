import BankData
import ExpBounds

namespace ArithScope.Fixed
open Finset
set_option maxRecDepth 10000
set_option maxHeartbeats 2000000

def entry (j : Fin 16) (t : ℕ) : ℤ :=
  primitive.getD ((j.val+1) / Nat.gcd (j.val+1) t - 1) 0

def arg (t : ℕ) := (1920 - ∑ j : Fin 16, entry j t).toNat
def raw (t : ℕ) : ℤ := ∑ j : Fin 16, (coeff.getD j.val 0 : ℤ) * entry j t
def H : ℕ := 10^18
def R : ℕ := 62747602425154578
def B : ℕ := 120 * 10^30
def point (i : Fin 240) := classes.getD i.val 0

def good (i : Fin 240) : Bool :=
  let t := point i
  decide ((∑ j : Fin 16, entry j t) ≤ 1920 ∧ 0 ≤ raw t) &&
  ((H - R) * hi (arg t) * B ≤ H * scale * (raw t).toNat) &&
  (H * scale * (raw t).toNat ≤ (H + R) * lo (arg t) * B)

theorem all_good : ∀ i, good i = true := by decide +kernel

theorem classes_valid : classes.length = 240 ∧ classes.Nodup ∧
    ∀ i, point i ∣ 720720 := by decide +kernel

theorem cancel : ∀ j, entry j (point 3) * 2 + entry j (point 5) + entry j (point 239) * 2 =
    entry j (point 36) + entry j (point 92) + entry j (point 132) +
    entry j (point 133) + entry j (point 140) := by decide +kernel

def L : ℕ := 62747602425154577
def low (i : Fin 240) := lo (arg (point i))
def high (i : Fin 240) := hi (arg (point i))
theorem gap : (H - L) * (low 3 * 2 + low 5 + low 239 * 2) ≥
    (H + L) * (high 36 + high 92 + high 132 + high 133 + high 140) := by decide +kernel

end ArithScope.Fixed
