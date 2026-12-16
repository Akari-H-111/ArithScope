import Residues
import Mathlib.Data.ZMod.Basic

/-!
# The CRT digit code

A digit grid where digit `j` is a residue modulo a radix `P j` and has place value `Q j`.
A natural number `n` has digit `(n / Q j) mod P j` at `j`. The digits that matter modulo `m`
are those whose weight `Q j * P j` divides `m`.

If distinct residues below `m` have distinct digits there (`Separates`), and the radices of
those digits multiply to `m`, then reading the digits gives a code `Point → Fin m`.
The code is onto, it identifies exactly the points that agree on those digits, and it
sends the digits of `n` to `n % m`. These are the `onto` and `same` hypotheses of
`Grid.count_residues`, so `Grid.arithmetic_minimum` applies to any such bank.

For the default bank `M = {1, …, 16}` the grid is `Fin 10` with radices
`2, 2, 2, 2, 3, 3, 5, 7, 11, 13` and place values `1, 2, 4, 8, 1, 3, 1, 1, 1, 1`.
The finite hypotheses are checked by `decide +kernel` (kernel reduction, no extra axioms).
-/

set_option linter.unusedSectionVars false

open Finset
namespace Grid
namespace CRTCode
noncomputable section

variable {D : Type} [Fintype D] [DecidableEq D]

/-- The digit at `j` is a residue modulo the radix `P j`. -/
abbrev Z (P : D → ℕ) (j : D) := ZMod (P j)

variable (P Q : D → ℕ) [∀ j, NeZero (P j)]

/-- The digits that determine a residue modulo `m`. -/
def digits (m : ℕ) : Finset D := univ.filter fun j => Q j * P j ∣ m

/-- The digits of a natural number `n`: `(n / Q j) mod P j` at `j`. -/
def expand (n : ℕ) : Point (Z P) := fun j => ((n / Q j : ℕ) : ZMod (P j))

/-- The order of a digit point: the lcm of the weights of its nonzero digits. -/
def order (x : Point (Z P)) : ℕ := (supp x).lcm fun j => Q j * P j

/-- The families of digit sets used by a bank `M`. -/
def bank (M : Finset ℕ) : Finset (Finset D) := M.biUnion fun m => (digits P Q m).powerset

theorem subset_iff_dvd (x : Point (Z P)) (m : ℕ) :
    supp x ⊆ digits P Q m ↔ order P Q x ∣ m := by
  rw [order, Finset.lcm_dvd_iff]
  constructor
  · intro h j hj
    exact (mem_filter.mp (h hj)).2
  · intro h j hj
    exact mem_filter.mpr ⟨mem_univ _, h j hj⟩

/-- Digits in `digits m` see only the residue modulo `m`. -/
theorem expand_mod (n m : ℕ) (j : D) (hj : j ∈ digits P Q m) :
    expand P Q n j = expand P Q (n % m) j := by
  have hd : Q j * P j ∣ m := (mem_filter.mp hj).2
  have key : n / Q j % P j = n % m / Q j % P j := by
    rw [← Nat.mod_mul_right_div_self, ← Nat.mod_mul_right_div_self,
      Nat.mod_mod_of_dvd _ hd]
  show ((n / Q j : ℕ) : ZMod (P j)) = ((n % m / Q j : ℕ) : ZMod (P j))
  rw [← ZMod.natCast_mod (n / Q j) (P j), key, ZMod.natCast_mod]

/-- The digits of `x` on the set `s`. -/
def restrict (s : Finset D) (x : Point (Z P)) : (∀ j : ↥s, ZMod (P j)) := fun j => x j

theorem restrict_eq_iff (s : Finset D) (x y : Point (Z P)) :
    restrict P s x = restrict P s y ↔ mask s x = mask s y := by
  constructor
  · intro h
    funext j
    by_cases hj : j ∈ s
    · simpa [mask, hj, restrict] using congrFun h ⟨j, hj⟩
    · simp [mask, hj]
  · intro h
    funext j
    simpa [mask, j.property, restrict] using congrFun h j.1

theorem card_restrict (s : Finset D) :
    Fintype.card (∀ j : ↥s, ZMod (P j)) = ∏ j ∈ s, P j := by
  rw [Fintype.card_pi]
  simp only [ZMod.card]
  exact prod_coe_sort s P

/-- Distinct residues below `m` have distinct digits in `digits m` (the CRT uniqueness). -/
def Separates (m : ℕ) : Prop :=
  ∀ a < m, ∀ b < m, (∀ j ∈ digits P Q m, a / Q j % P j = b / Q j % P j) → a = b

/-- Residues below `m`, read as digits on `digits m`. -/
def toDigits (m : ℕ) : Fin m → (∀ j : ↥(digits P Q m), ZMod (P j)) :=
  fun a => restrict P (digits P Q m) (expand P Q a)

theorem toDigits_injective (m : ℕ) (sep : Separates P Q m) :
    Function.Injective (toDigits P Q m) := by
  intro a b h
  apply Fin.ext
  apply sep a a.2 b b.2
  intro j hj
  have e := congrFun h ⟨j, hj⟩
  simp only [toDigits, restrict, expand] at e
  simpa [ZMod.val_natCast] using congrArg ZMod.val e

theorem toDigits_bijective (m : ℕ) (sep : Separates P Q m)
    (card : ∏ j ∈ digits P Q m, P j = m) : Function.Bijective (toDigits P Q m) :=
  (Fintype.bijective_iff_injective_and_card _).mpr
    ⟨toDigits_injective P Q m sep, by rw [Fintype.card_fin, card_restrict, card]⟩

section code
variable (m : ℕ) (sep : Separates P Q m) (card : ∏ j ∈ digits P Q m, P j = m)

/-- The CRT code: the residue below `m` whose digits on `digits m` are those of `x`. -/
def code : Point (Z P) → Fin m := fun x =>
  (Equiv.ofBijective _ (toDigits_bijective P Q m sep card)).symm (restrict P (digits P Q m) x)

theorem code_expand (a : Fin m) : code P Q m sep card (expand P Q a) = a :=
  (Equiv.ofBijective _ (toDigits_bijective P Q m sep card)).symm_apply_apply a

theorem code_onto : Function.Surjective (code P Q m sep card) :=
  fun a => ⟨expand P Q a, code_expand P Q m sep card a⟩

theorem code_same (x y : Point (Z P)) :
    code P Q m sep card x = code P Q m sep card y ↔
      mask (digits P Q m) x = mask (digits P Q m) y := by
  unfold code
  rw [Equiv.apply_eq_iff_eq]
  exact restrict_eq_iff P _ x y

/-- The code reads the natural residue: the digits of `n` go to `n % m`. -/
theorem code_natural (n : ℕ) (hm : 0 < m) :
    code P Q m sep card (expand P Q n) = ⟨n % m, Nat.mod_lt n hm⟩ := by
  have h : restrict P (digits P Q m) (expand P Q n) =
      restrict P (digits P Q m) (expand P Q (n % m)) := by
    funext j
    exact expand_mod P Q n m j j.property
  have e := code_expand P Q m sep card ⟨n % m, Nat.mod_lt n hm⟩
  unfold code at e ⊢
  rw [h]
  exact e

end code

/-- `arithmetic_minimum` for any bank whose digit sets carry a CRT code. -/
theorem crt_minimum (M : Finset ℕ)
    (pos : ∀ d ∈ M, 0 < d) (closed : ∀ d ∈ M, ∀ k, k ∣ d → k ∈ M)
    (sep : ∀ m ∈ M, Separates P Q m) (card : ∀ m ∈ M, ∏ j ∈ digits P Q m, P j = m)
    (top : ℕ → ℕ) (best : ∀ d ∈ M, top d ∈ M ∧ d ∣ top d ∧ ∀ m ∈ M, d ∣ m → m ≤ top d) :
    IsLeast {n | ∃ rows : Label (X := Z P) (bank P Q M) → Point (Z P) → ℝ,
        valid (bank P Q M) rows ∧ cost (bank P Q M) rows = n}
      (∑ d ∈ M, d.totient * (Fintype.card (Point (Z P)) / top d)) := by
  have down : ∀ s ∈ bank P Q M, ∀ t, t ⊆ s → t ∈ bank P Q M := by
    intro s hs t ht
    simp only [bank, mem_biUnion, mem_powerset] at hs ⊢
    obtain ⟨m, hm, hsm⟩ := hs
    exact ⟨m, hm, ht.trans hsm⟩
  have span : ∀ s ∈ bank P Q M, ∃ m ∈ M, s ⊆ digits P Q m := by
    intro s hs
    simpa only [bank, mem_biUnion, mem_powerset] using hs
  have inside : ∀ m ∈ M, digits P Q m ∈ bank P Q M := by
    intro m hm
    simp only [bank, mem_biUnion, mem_powerset]
    exact ⟨m, hm, Subset.rfl⟩
  have mem : ∀ i : Label (X := Z P) (bank P Q M), order P Q i.val ∈ M := by
    intro i
    obtain ⟨m, hm, hs⟩ := span _ i.property
    exact closed m hm _ ((subset_iff_dvd P Q i.val m).mp hs)
  exact arithmetic_minimum (X := Z P) (bank P Q M) M (digits P Q) (fun i => order P Q i.val)
    down pos closed mem span inside (fun i m _ => subset_iff_dvd P Q i.val m)
    (fun m hm => (count_residues (X := Z P) (bank P Q M) down (digits P Q m) (inside m hm) m
      (code P Q m (sep m hm) (card m hm)) (code_onto P Q m (sep m hm) (card m hm))
      (code_same P Q m (sep m hm) (card m hm))).1)
    (fun m hm => (count_residues (X := Z P) (bank P Q M) down (digits P Q m) (inside m hm) m
      (code P Q m (sep m hm) (card m hm)) (code_onto P Q m (sep m hm) (card m hm))
      (code_same P Q m (sep m hm) (card m hm))).2)
    top best

end

/-! ## The default bank `M = {1, …, 16}` -/

/-- Radices: four binary digits (16), two ternary digits (9), then 5, 7, 11, 13. -/
def radix : Fin 10 → ℕ := ![2, 2, 2, 2, 3, 3, 5, 7, 11, 13]

/-- Place values inside each prime block. -/
def place : Fin 10 → ℕ := ![1, 2, 4, 8, 1, 3, 1, 1, 1, 1]

instance radix_neZero (j : Fin 10) : NeZero (radix j) := ⟨by revert j; decide⟩

/-- The largest multiple of `d` in `{1, …, 16}`. -/
def top16 (d : ℕ) : ℕ := d * (16 / d)

theorem default_separates : ∀ m ∈ Finset.Icc 1 16, Separates radix place m := by
  unfold Separates
  decide +kernel

theorem default_card : ∀ m ∈ Finset.Icc 1 16, ∏ j ∈ digits radix place m, radix j = m := by
  decide +kernel

theorem default_best : ∀ d ∈ Finset.Icc 1 16, top16 d ∈ Finset.Icc 1 16 ∧ d ∣ top16 d ∧
    ∀ m ∈ Finset.Icc 1 16, d ∣ m → m ≤ top16 d := by
  decide +kernel

theorem default_pos : ∀ d ∈ Finset.Icc 1 16, 0 < d := by
  intro d hd
  exact (Finset.mem_Icc.mp hd).1

theorem default_closed : ∀ d ∈ Finset.Icc 1 16, ∀ k, k ∣ d → k ∈ Finset.Icc 1 16 := by
  intro d hd k hk
  have h := Finset.mem_Icc.mp hd
  exact Finset.mem_Icc.mpr ⟨Nat.pos_of_dvd_of_pos hk h.1,
    le_trans (Nat.le_of_dvd h.1 hk) h.2⟩

theorem default_card_point : Fintype.card (Point (Z radix)) = 720720 := by
  rw [Fintype.card_pi]
  simp only [ZMod.card]
  decide +kernel

/-- The default CRT code reads natural residues: digits of `n` go to `n % m`. -/
theorem default_code_natural (m : ℕ) (hm : m ∈ Finset.Icc 1 16) (n : ℕ) :
    code radix place m (default_separates m hm) (default_card m hm) (expand radix place n) =
      ⟨n % m, Nat.mod_lt n (default_pos m hm)⟩ :=
  code_natural radix place m _ _ n (default_pos m hm)

/-- The minimum number of writes for the default bank `{1, …, 16}` on the CRT digit grid. -/
theorem default_minimum :
    IsLeast {n | ∃ rows : Label (X := Z radix) (bank radix place (Finset.Icc 1 16)) →
        Point (Z radix) → ℝ,
        valid (bank radix place (Finset.Icc 1 16)) rows ∧
          cost (bank radix place (Finset.Icc 1 16)) rows = n}
      4460760 := by
  have h := crt_minimum radix place (Finset.Icc 1 16) default_pos default_closed
    default_separates default_card top16 default_best
  rw [default_card_point] at h
  have e : (∑ d ∈ Finset.Icc 1 16, d.totient * (720720 / top16 d)) = 4460760 := by
    decide +kernel
  rwa [e] at h

#print axioms code_same
#print axioms code_natural
#print axioms crt_minimum
#print axioms default_code_natural
#print axioms default_minimum

end CRTCode
end Grid
